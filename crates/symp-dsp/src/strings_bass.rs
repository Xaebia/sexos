//! Project SYMP — SYMP-Class Solo Strings & SYMP Bass-Class Physical Modeling Bass Suite.
//!
//! Two studio-grade, zero-external-dependency, zero-allocation-in-`process()`,
//! bit-deterministic, sample-rate-invariant pure-Rust DSP engines:
//!
//! 1. `SympStringsEngine` — SYMP-class Solo Violin (`SYMP`) & Solo Cello (`SYMP`):
//!    - 48-harmonic phase-synchronous Chebyshev additive bank (zero per-harmonic trig)
//!    - Stationary acoustic body formant envelopes (Concert Violin: A0 ~277 Hz, B1- ~460 Hz,
//!      B1+ ~536 Hz, Bridge Hill 2.2-2.9 kHz; Concert Cello: A0 ~100 Hz, B1 ~175 Hz,
//!      chest ~360 Hz, Bridge Hill 1.1-1.6 kHz)
//!    - Bow-hair rosin noise shaper proportional to bow pressure & acceleration
//!    - Sordino bridge mute filter, continuous Bow/Pizz Position (`sul ponticello` <-> `sul tasto`),
//!      Bow Pressure, Tremolo (9-12 Hz alternating bow-direction modulation), Harmonics (octave/12th
//!      flageolet), Pizzicato (fast plucked decay + finger-pad transient), and Listening Room FDN.
//!
//! 2. `SympBassEngine` — SYMP Bass-class 4-Voice Physical Modeling Bass Suite:
//!    - Models: `SplitCoil70s`, `DualCoil70s`, `FretlessStudio`, `UprightDouble`, `AluminumSlap`
//!    - Play styles: `Finger`, `Pick`, `Slap`
//!    - Continuous pluck position (`3.5"..9.0"` spatial comb filter), continuous palm muting %,
//!      fret-buzz nonlinearity (disabled on `FretlessStudio` & `UprightDouble`, replaced by
//!      fretless mwah glide & woody bloom), Neck/Bridge pickup selector + Piezo blend,
//!      Active/Passive 3-band EQ, String Age (new roundwound <-> warm flatwound), distinct body
//!      resonators (`AluminumSlap` metallic overtones, `UprightDouble` carved spruce double-bass
//!      body modes, electric models with tube tube warmth via `Adaa1Tanh`), and studio room reverb.

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{
    midi_note_to_hz, ParamId, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument,
};

use crate::primitives::{Adaa1Tanh, CytomicSvf, PlateReverb, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::space::{soft_limit, FdnSpace};
use crate::waveguide::{Allpass1, FracDelayLine, LossFilter};

// ============================================================================
// Shared Sample-Rate-Invariant DSP Helpers (Zero-Allocation in `process()`)
// ============================================================================

/// Sample-rate-invariant exponential decay multiplier per sample: `exp(-1 / (tau * fs))`.
#[inline]
fn sr_decay(tau_s: f32, fs: f32) -> f32 {
    (-1.0 / (tau_s.max(1e-5) * fs.max(8000.0))).exp()
}

/// Maps a 48 kHz `LossFilter` brightness parameter into an equivalent sample-rate-invariant
/// brightness at `fs` so bass string damping timbre matches across 48 kHz and 96 kHz.
#[inline]
fn sr_brightness(bright_48k: f32, fs: f32) -> f32 {
    let a_48k = (1.0 - bright_48k.clamp(0.08, 0.98)).clamp(0.02, 0.92);
    let a_sr = a_48k.powf(48_000.0 / fs.max(8000.0)).clamp(0.02, 0.92);
    (1.0 - a_sr).clamp(0.08, 0.98)
}

/// Equal-power stereo pan gains for `pan` in `[-1.0, 1.0]`.
#[inline]
fn pan_gains(pan: f32) -> (f32, f32) {
    let p = pan.clamp(-1.0, 1.0);
    let angle = (p + 1.0) * 0.25 * PI;
    (angle.cos(), angle.sin())
}

// ============================================================================
// 1. SympStringsEngine — SYMP-Class Solo Violin (SYMP) & Solo Cello (SYMP)
// ============================================================================

const SYMP_HARMONICS: usize = 48;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StringModel {
    SoloViolin,
    SoloCello,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StringPlayMode {
    Bow,
    Pizzicato,
    Tremolo,
    Harmonics,
}

#[derive(Debug, Clone, Copy)]
pub struct StringsPreset {
    pub model: StringModel,
    pub play_mode: StringPlayMode,
    /// Bow or pluck position: `0.0` = sul ponticello (bright near bridge), `1.0` = sul tasto (warm).
    pub bow_position: f32,
    /// Bow pressure (`0.0..=1.0`): drives upper-harmonic bite and rosin friction.
    pub bow_pressure: f32,
    /// Rosin grit noise amount (`0.0..=1.0`).
    pub rosin_noise: f32,
    /// Sordino bridge mute (`0.0` = open, `1.0` = full mute).
    pub sordino: f32,
    /// Natural vibrato depth (`0.0..=1.0`).
    pub vibrato_depth: f32,
    /// Natural vibrato rate in Hz (`3.0..=8.0`).
    pub vibrato_rate_hz: f32,
    /// Tremolo bow-alternation rate in Hz (`9.0..=12.0`).
    pub tremolo_rate_hz: f32,
    /// Legato portamento glide time in milliseconds.
    pub portamento_ms: f32,
    /// Body resonance warmth mix (`0.0..=1.0`).
    pub body_mix: f32,
    /// Listening Room FDN wet mix (`0.0..=1.0`).
    pub room_mix: f32,
    /// Master output gain (`0.0..=1.2`).
    pub master_gain: f32,
}

impl StringsPreset {
    /// SYMP Solo Violin — expressive Italian soloist violin with concert violin body formants.
    pub fn solo_violin() -> Self {
        Self {
            model: StringModel::SoloViolin,
            play_mode: StringPlayMode::Bow,
            bow_position: 0.32,
            bow_pressure: 0.58,
            rosin_noise: 0.28,
            sordino: 0.0,
            vibrato_depth: 0.34,
            vibrato_rate_hz: 5.7,
            tremolo_rate_hz: 10.8,
            portamento_ms: 42.0,
            body_mix: 0.90,
            room_mix: 0.24,
            master_gain: 0.88,
        }
    }

    /// SYMP Solo Cello — deep resonant Italian cello with rich chest and bridge-hill presence.
    pub fn solo_cello() -> Self {
        Self {
            model: StringModel::SoloCello,
            play_mode: StringPlayMode::Bow,
            bow_position: 0.38,
            bow_pressure: 0.64,
            rosin_noise: 0.30,
            sordino: 0.0,
            vibrato_depth: 0.32,
            vibrato_rate_hz: 4.9,
            tremolo_rate_hz: 9.6,
            portamento_ms: 58.0,
            body_mix: 0.92,
            room_mix: 0.26,
            master_gain: 0.88,
        }
    }

    /// Violin Con Sordino — veiled, intimate muted Concert violin with attenuated bridge hill.
    pub fn violin_sordino() -> Self {
        Self {
            model: StringModel::SoloViolin,
            play_mode: StringPlayMode::Bow,
            bow_position: 0.56,
            bow_pressure: 0.42,
            rosin_noise: 0.18,
            sordino: 0.88,
            vibrato_depth: 0.30,
            vibrato_rate_hz: 5.4,
            tremolo_rate_hz: 10.2,
            portamento_ms: 50.0,
            body_mix: 0.86,
            room_mix: 0.30,
            master_gain: 0.90,
        }
    }

    /// Cello Pizzicato — woody plucked Concert cello with tactile finger-pad transient & warm decay.
    pub fn cello_pizzicato() -> Self {
        Self {
            model: StringModel::SoloCello,
            play_mode: StringPlayMode::Pizzicato,
            bow_position: 0.62,
            bow_pressure: 0.50,
            rosin_noise: 0.08,
            sordino: 0.0,
            vibrato_depth: 0.14,
            vibrato_rate_hz: 4.7,
            tremolo_rate_hz: 9.5,
            portamento_ms: 15.0,
            body_mix: 0.94,
            room_mix: 0.24,
            master_gain: 0.92,
        }
    }
}

/// Stationary Lorentzian acoustic body formant evaluation at harmonic frequency `f_hz`.
#[inline]
fn lorentz_peak(f_hz: f32, center_hz: f32, half_bw_hz: f32, gain: f32) -> f32 {
    let x = (f_hz - center_hz) / half_bw_hz;
    gain / (1.0 + x * x)
}

/// Evaluates the stationary acoustic body transfer magnitude `H_body(f)` for the selected model.
/// Because this is evaluated per-harmonic at instantaneous frequency `k * f0(t)`, vibrato sweeps
/// harmonics across stationary wood & air resonances just like a real acoustic instrument.
#[inline]
fn eval_body_formant(model: StringModel, f_hz: f32, sordino: f32) -> f32 {
    let mute = sordino.clamp(0.0, 1.0);
    match model {
        StringModel::SoloViolin => {
            // Concert Violin (concert violinus):
            // A0 ~277 Hz, B1- ~460 Hz, B1+ ~536 Hz, CBR warmth ~920 Hz, Bridge Hill 2.2-2.9 kHz
            let a0 = lorentz_peak(f_hz, 277.0, 32.0, 1.35);
            let b1_minus = lorentz_peak(f_hz, 460.0, 44.0, 1.45);
            let b1_plus = lorentz_peak(f_hz, 536.0, 50.0, 1.60);
            let mid_wood = lorentz_peak(f_hz, 920.0, 140.0, 0.55);
            // Sordino loads the bridge and strongly damps the Bridge Hill (2.2-2.9 kHz)
            let bh_gain = 1.95 * (1.0 - 0.78 * mute);
            let bridge_hill = lorentz_peak(f_hz, 2550.0, 420.0, bh_gain);
            // High-frequency radiation rolloff
            let hf_cut = 5800.0 - 3000.0 * mute;
            let hf_roll = 1.0 / (1.0 + (f_hz / hf_cut).powi(2));
            (0.42 + a0 + b1_minus + b1_plus + mid_wood + bridge_hill) * hf_roll
        }
        StringModel::SoloCello => {
            // Concert Cello (Italian Soloist):
            // A0 ~100 Hz, B1 ~175 Hz, chest ~360 Hz, mid ~680 Hz, Bridge Hill 1.1-1.6 kHz
            let a0 = lorentz_peak(f_hz, 100.0, 16.0, 1.55);
            let b1 = lorentz_peak(f_hz, 175.0, 26.0, 1.65);
            let chest = lorentz_peak(f_hz, 360.0, 62.0, 1.15);
            let mid_wood = lorentz_peak(f_hz, 680.0, 120.0, 0.50);
            let bh_gain = 1.75 * (1.0 - 0.76 * mute);
            let bridge_hill = lorentz_peak(f_hz, 1350.0, 280.0, bh_gain);
            let hf_cut = 3900.0 - 2000.0 * mute;
            let hf_roll = 1.0 / (1.0 + (f_hz / hf_cut).powi(2));
            (0.40 + a0 + b1 + chest + mid_wood + bridge_hill) * hf_roll
        }
    }
}

pub struct SympStringsEngine {
    sample_rate: f32,
    preset: StringsPreset,
    // Voice state (expressive legato mono solo string)
    active: bool,
    held: bool,
    sustain_pedal: bool,
    current_note: u8,
    velocity: f32,
    target_freq_hz: f32,
    current_freq_hz: f32,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    channel_pressure: f32,
    // Oscillator & modulation phases
    osc_phase: f32,
    vib_phase: f32,
    trem_phase: f32,
    // Envelopes & dynamics
    bow_env: f32,
    prev_bow_vel: f32,
    bow_accel_env: f32,
    vib_delay_env: f32,
    pizz_age_s: f32,
    pizz_transient_env: f32,
    pizz_knock_env: f32,
    // Smoothers
    expr_smooth: Smoother,
    pressure_smooth: Smoother,
    bow_pos_smooth: Smoother,
    sordino_smooth: Smoother,
    vib_depth_smooth: Smoother,
    room_mix_smooth: Smoother,
    // Rosin noise & transient shapers
    rng: DetRng,
    rosin_bp_main: CytomicSvf,
    rosin_bp_air: CytomicSvf,
    pizz_pad_svf: CytomicSvf,
    body_transient_svf_a: CytomicSvf,
    body_transient_svf_b: CytomicSvf,
    sordino_lp: CytomicSvf,
    sordino_notch: CytomicSvf,
    // Subtle organic pitch micro-drift
    drift_lp: f32,
    // Listening Room FDN + output DC blockers
    room_fdn: Box<FdnSpace>,
    out_dc_l: SrDcBlocker,
    out_dc_r: SrDcBlocker,
}

impl SympStringsEngine {
    pub fn new(sample_rate: f32, preset: StringsPreset) -> Self {
        let fs = sample_rate.max(8000.0);
        let default_hz = match preset.model {
            StringModel::SoloViolin => 440.0,
            StringModel::SoloCello => 130.81,
        };
        Self {
            sample_rate: fs,
            preset,
            active: false,
            held: false,
            sustain_pedal: false,
            current_note: 69,
            velocity: 0.0,
            target_freq_hz: default_hz,
            current_freq_hz: default_hz,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            channel_pressure: 0.0,
            osc_phase: 0.0,
            vib_phase: 0.0,
            trem_phase: 0.0,
            bow_env: 0.0,
            prev_bow_vel: 0.0,
            bow_accel_env: 0.0,
            vib_delay_env: 0.0,
            pizz_age_s: 0.0,
            pizz_transient_env: 0.0,
            pizz_knock_env: 0.0,
            expr_smooth: Smoother::new(0.84, 4.5, fs),
            pressure_smooth: Smoother::new(preset.bow_pressure, 5.0, fs),
            bow_pos_smooth: Smoother::new(preset.bow_position, 12.0, fs),
            sordino_smooth: Smoother::new(preset.sordino, 15.0, fs),
            vib_depth_smooth: Smoother::new(preset.vibrato_depth, 8.0, fs),
            room_mix_smooth: Smoother::new(preset.room_mix, 15.0, fs),
            rng: DetRng::new(0x5357_414D_5354_5233),
            rosin_bp_main: CytomicSvf::new(),
            rosin_bp_air: CytomicSvf::new(),
            pizz_pad_svf: CytomicSvf::new(),
            body_transient_svf_a: CytomicSvf::new(),
            body_transient_svf_b: CytomicSvf::new(),
            sordino_lp: CytomicSvf::new(),
            sordino_notch: CytomicSvf::new(),
            drift_lp: 0.0,
            room_fdn: Box::new(FdnSpace::new(fs)),
            out_dc_l: SrDcBlocker::new(fs, 16.0),
            out_dc_r: SrDcBlocker::new(fs, 16.0),
        }
    }

    pub fn preset(&self) -> StringsPreset {
        self.preset
    }

    pub fn set_preset(&mut self, preset: StringsPreset) {
        self.preset = preset;
        self.pressure_smooth.set_target(preset.bow_pressure.clamp(0.0, 1.0));
        self.bow_pos_smooth.set_target(preset.bow_position.clamp(0.0, 1.0));
        self.sordino_smooth.set_target(preset.sordino.clamp(0.0, 1.0));
        self.vib_depth_smooth.set_target(preset.vibrato_depth.clamp(0.0, 1.0));
        self.room_mix_smooth.set_target(preset.room_mix.clamp(0.0, 1.0));
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let fs = sample_rate.max(8000.0);
        self.sample_rate = fs;
        self.expr_smooth.set_time_ms(4.5, fs);
        self.pressure_smooth.set_time_ms(5.0, fs);
        self.bow_pos_smooth.set_time_ms(12.0, fs);
        self.sordino_smooth.set_time_ms(15.0, fs);
        self.vib_depth_smooth.set_time_ms(8.0, fs);
        self.room_mix_smooth.set_time_ms(15.0, fs);
        self.room_fdn = Box::new(FdnSpace::new(fs));
        self.out_dc_l.set_sample_rate(fs, 16.0);
        self.out_dc_r.set_sample_rate(fs, 16.0);
    }

    pub fn reset(&mut self) {
        self.active = false;
        self.held = false;
        self.sustain_pedal = false;
        self.velocity = 0.0;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.channel_pressure = 0.0;
        self.osc_phase = 0.0;
        self.vib_phase = 0.0;
        self.trem_phase = 0.0;
        self.bow_env = 0.0;
        self.prev_bow_vel = 0.0;
        self.bow_accel_env = 0.0;
        self.vib_delay_env = 0.0;
        self.pizz_age_s = 0.0;
        self.pizz_transient_env = 0.0;
        self.pizz_knock_env = 0.0;
        self.expr_smooth.reset(0.84);
        self.pressure_smooth.reset(self.preset.bow_pressure);
        self.bow_pos_smooth.reset(self.preset.bow_position);
        self.sordino_smooth.reset(self.preset.sordino);
        self.vib_depth_smooth.reset(self.preset.vibrato_depth);
        self.room_mix_smooth.reset(self.preset.room_mix);
        self.rosin_bp_main.clear();
        self.rosin_bp_air.clear();
        self.pizz_pad_svf.clear();
        self.body_transient_svf_a.clear();
        self.body_transient_svf_b.clear();
        self.sordino_lp.clear();
        self.sordino_notch.clear();
        self.drift_lp = 0.0;
        self.room_fdn.clear();
        self.out_dc_l.clear();
        self.out_dc_r.clear();
    }

    #[inline]
    fn note_min_hz(&self) -> f32 {
        match self.preset.model {
            StringModel::SoloViolin => 190.0, // G3 = 196 Hz
            StringModel::SoloCello => 60.0,     // C2 = 65.4 Hz
        }
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 0.0001 {
                    if note == self.current_note {
                        self.held = false;
                    }
                    return;
                }
                let legato = self.active && self.held && self.bow_env > 0.05;
                self.current_note = note;
                self.velocity = velocity.clamp(0.05, 1.0);
                self.held = true;
                self.active = true;
                let freq = midi_note_to_hz(note as f32).max(self.note_min_hz() * 0.5);
                self.target_freq_hz = freq;
                if !legato {
                    self.current_freq_hz = freq;
                    self.vib_delay_env = 0.0;
                    // Fresh bow attack accent
                    self.bow_accel_env = (self.bow_accel_env + 0.55 * self.velocity).min(1.5);
                }
                // Trigger pizzicato pluck timer, finger-pad transient & woody body-knock thump
                self.pizz_age_s = 0.0;
                self.pizz_transient_env = self.velocity;
                self.pizz_knock_env = self.velocity;
                if self.preset.play_mode == StringPlayMode::Pizzicato {
                    self.bow_env = self.velocity;
                }
            }
            SympEventKind::NoteOff { note } => {
                if note == self.current_note {
                    self.held = false;
                }
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-12.0, 12.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                let v = value.clamp(0.0, 1.0);
                match cc {
                    1 => {
                        self.mod_wheel = v;
                        self.vib_depth_smooth
                            .set_target((self.preset.vibrato_depth + 0.65 * v).clamp(0.0, 1.0));
                    }
                    2 | 11 => self.expr_smooth.set_target(v),
                    7 => self.preset.master_gain = (v * 1.15).clamp(0.0, 1.2),
                    64 => self.sustain_pedal = v >= 0.5,
                    71 => self.pressure_smooth.set_target(v),
                    74 => self.bow_pos_smooth.set_target(v),
                    _ => {}
                }
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.channel_pressure = pressure.clamp(0.0, 1.0);
            }
            SympEventKind::ParamSet { id, norm } => {
                let v = norm.clamp(0.0, 1.0);
                match id {
                    ParamId::Expression => self.expr_smooth.set_target(v),
                    ParamId::BowPressure => {
                        self.preset.bow_pressure = v;
                        self.pressure_smooth.set_target(v);
                    }
                    ParamId::BowPosition => {
                        self.preset.bow_position = v;
                        self.bow_pos_smooth.set_target(v);
                    }
                    ParamId::RosinNoise => self.preset.rosin_noise = v,
                    ParamId::VibratoDepth => {
                        self.preset.vibrato_depth = v;
                        self.vib_depth_smooth.set_target(v);
                    }
                    ParamId::VibratoRate => self.preset.vibrato_rate_hz = 3.2 + 4.4 * v,
                    ParamId::BodyResonance => self.preset.body_mix = v,
                    ParamId::PortamentoMs => self.preset.portamento_ms = 5.0 + 180.0 * v,
                    ParamId::RoomMix => {
                        self.preset.room_mix = v;
                        self.room_mix_smooth.set_target(v);
                    }
                    ParamId::MasterGain => self.preset.master_gain = v * 1.15,
                    _ => {}
                }
            }
            _ => {}
        }
    }

    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        let fs = self.sample_rate;
        let inv_fs = 1.0 / fs;

        let porta_tau = (self.preset.portamento_ms * 0.001).max(0.002);
        let porta_a = sr_decay(porta_tau, fs);
        let bow_atk_a = sr_decay(0.032, fs);
        let bow_rel_a = sr_decay(0.095, fs);
        let accel_rel_a = sr_decay(0.045, fs);
        let vib_ramp_a = sr_decay(0.14, fs);
        let pizz_pad_a = sr_decay(0.0055, fs);
        let pizz_knock_a = sr_decay(0.032, fs);
        let drift_a = sr_decay(0.35, fs);

        let (pan_l, pan_r) = match self.preset.model {
            StringModel::SoloViolin => pan_gains(-0.14),
            StringModel::SoloCello => pan_gains(0.14),
        };

        let mut ev_idx = 0usize;

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let expr = self.expr_smooth.next().clamp(0.0, 1.0);
            let pressure = (self.pressure_smooth.next() + 0.25 * self.channel_pressure).clamp(0.05, 1.0);
            let bow_pos = self.bow_pos_smooth.next().clamp(0.0, 1.0);
            let sordino = self.sordino_smooth.next().clamp(0.0, 1.0);
            let vib_depth = (self.vib_depth_smooth.next() + 0.20 * self.channel_pressure).clamp(0.0, 1.0);
            let room_mix = self.room_mix_smooth.next().clamp(0.0, 1.0);

            let note_on = self.held || self.sustain_pedal;

            // Update bow / pizzicato envelope
            match self.preset.play_mode {
                StringPlayMode::Pizzicato => {
                    if self.active {
                        self.pizz_age_s += inv_fs;
                        let pizz_tau = match self.preset.model {
                            StringModel::SoloViolin => 0.42,
                            StringModel::SoloCello => 0.72,
                        };
                        let decay = sr_decay(pizz_tau, fs);
                        self.bow_env *= decay;
                        self.pizz_transient_env *= pizz_pad_a;
                        self.pizz_knock_env *= pizz_knock_a;
                        if self.bow_env < 1e-5 {
                            self.bow_env = 0.0;
                            self.active = false;
                        }
                    }
                }
                StringPlayMode::Bow | StringPlayMode::Tremolo | StringPlayMode::Harmonics => {
                    let target = if note_on && self.active {
                        self.velocity * (0.28 + 0.72 * expr)
                    } else {
                        0.0
                    };
                    let coeff = if target > self.bow_env { bow_atk_a } else { bow_rel_a };
                    self.bow_env = target + coeff * (self.bow_env - target);
                    if !note_on && self.bow_env < 1e-5 {
                        self.bow_env = 0.0;
                        self.active = false;
                    }
                }
            }

            // Smooth portamento pitch glide
            self.current_freq_hz =
                self.target_freq_hz + porta_a * (self.current_freq_hz - self.target_freq_hz);

            // Vibrato & subtle organic pitch drift
            if note_on && self.active {
                self.vib_delay_env = 1.0 - (1.0 - self.vib_delay_env) * vib_ramp_a;
            } else {
                self.vib_delay_env *= bow_rel_a;
            }

            let white = self.rng.next_bipolar();
            self.drift_lp = white * (1.0 - drift_a) + self.drift_lp * drift_a;

            let vib_rate = self.preset.vibrato_rate_hz.clamp(2.5, 8.5);
            self.vib_phase += vib_rate * inv_fs;
            if self.vib_phase >= 1.0 {
                self.vib_phase -= 1.0;
            }
            let vib_sin = (self.vib_phase * TAU).sin();
            let vib_semi = vib_sin * vib_depth * self.vib_delay_env * 0.42 + self.drift_lp * 0.04;

            // Tremolo 9-12 Hz alternating bow-direction modulation
            let trem_rate = self.preset.tremolo_rate_hz.clamp(9.0, 12.0);
            self.trem_phase += trem_rate * inv_fs;
            if self.trem_phase >= 1.0 {
                self.trem_phase -= 1.0;
            }
            let (trem_amp, trem_bite, trem_tilt) = if self.preset.play_mode == StringPlayMode::Tremolo {
                let s = (self.trem_phase * TAU).sin();
                // Full-wave rectified bow stroke velocity with sharp turnaround dips
                let stroke = s.abs().powf(0.55);
                // Bow reversal burst when s crosses zero
                let reversal = (1.0 - s.abs()).powi(3);
                // Up-bow vs down-bow micro-asymmetry
                let dir_tilt = if s >= 0.0 { 0.06 } else { -0.06 };
                (0.32 + 0.68 * stroke, reversal, dir_tilt)
            } else {
                (1.0, 0.0, 0.0)
            };

            let eff_bow_vel = self.bow_env * trem_amp;
            let raw_accel = ((eff_bow_vel - self.prev_bow_vel).abs() * fs * 0.004).min(1.5);
            self.prev_bow_vel = eff_bow_vel;
            self.bow_accel_env = raw_accel.max(self.bow_accel_env * accel_rel_a);

            let dry_mono = if self.active && self.bow_env > 1e-6 {
                let total_semi = self.pitch_bend_semi + vib_semi;
                let f0 = (self.current_freq_hz * 2.0_f32.powf(total_semi / 12.0))
                    .clamp(28.0, fs * 0.22);

                self.osc_phase += f0 * inv_fs;
                if self.osc_phase >= 1.0 {
                    self.osc_phase -= 1.0;
                }

                // 48-harmonic phase-synchronous Chebyshev recurrence
                let theta = self.osc_phase * TAU;
                let c1 = theta.cos();
                let s1 = theta.sin();

                let mut t_prev2 = 1.0_f32; // T_0 = cos(0)
                let mut t_prev1 = c1;      // T_1 = cos(theta)
                let mut u_prev2 = 0.0_f32; // U_{-1} = 0
                let mut u_prev1 = 1.0_f32; // U_0 = 1 -> sin(theta) = s1 * U_0

                // Bow/pizz position beta: sul ponticello (0.045) <-> sul tasto (0.28)
                let beta = 0.045 + 0.235 * bow_pos;
                // Spectral slope: sul ponticello brightens (-0.72), sul tasto warms (-1.48)
                let slope_exp = 0.72 + 0.76 * bow_pos - 0.18 * pressure + trem_tilt;
                // Helmholtz corner harmonic cutoff controlled by bow pressure & expression
                let corner_k = 6.0 + 26.0 * (0.45 * pressure + 0.55 * expr);
                let nyquist_start = fs * 0.40;
                let nyquist_end = fs * 0.445;

                let body_mix = self.preset.body_mix.clamp(0.0, 1.0);
                let mut harmonic_sum = 0.0_f32;

                for k in 1..=SYMP_HARMONICS {
                    let kf = k as f32;
                    let fk = kf * f0;
                    if fk >= nyquist_end {
                        break;
                    }

                    // Compute sin(k * theta) via Chebyshev U_{k-1}(cos(theta)) * sin(theta)
                    // (Bowed string Helmholtz wave is a phase-locked sawtooth sum of sin(k*theta)/k)
                    let sin_k = if k == 1 {
                        s1
                    } else {
                        let u_curr = 2.0 * c1 * u_prev1 - u_prev2;
                        u_prev2 = u_prev1;
                        u_prev1 = u_curr;
                        let t_curr = 2.0 * c1 * t_prev1 - t_prev2;
                        t_prev2 = t_prev1;
                        t_prev1 = t_curr;
                        // Slight phase coherence blend (primarily Helmholtz sine + tiny cosine warmth)
                        s1 * u_curr + 0.05 * t_curr
                    };

                    // Anti-aliasing Nyquist taper
                    let nyq_gain = if fk > nyquist_start {
                        ((nyquist_end - fk) / (nyquist_end - nyquist_start)).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };

                    // Play-mode spectral shaping
                    let mode_gain = match self.preset.play_mode {
                        StringPlayMode::Bow | StringPlayMode::Tremolo => {
                            // Bow-position spatial comb with finite bow-hair width floor
                            let comb = 0.28 + 0.72 * (kf * PI * beta).sin().abs();
                            let rolloff = 1.0 / (kf.powf(slope_exp) * (1.0 + (kf / corner_k).powi(2)));
                            comb * rolloff
                        }
                        StringPlayMode::Pizzicato => {
                            let comb = 0.22 + 0.78 * (kf * PI * beta).sin().abs();
                            // Two-stage pizzicato decay: fast initial shimmer on upper harmonics
                            // plus slower singing low-harmonic sustain tail (second polarization).
                            let damp_fast = 0.75 + 0.46 * kf * kf.sqrt();
                            let damp_tail = 0.28 + 0.22 * kf;
                            let partial_decay = if k <= 6 {
                                0.62 * (-self.pizz_age_s * damp_fast).exp()
                                    + 0.38 * (-self.pizz_age_s * damp_tail).exp()
                            } else {
                                (-self.pizz_age_s * damp_fast).exp()
                            };
                            let rolloff = 1.0 / kf.powf(1.05 + 0.45 * bow_pos);
                            comb * rolloff * partial_decay * 1.45
                        }
                        StringPlayMode::Harmonics => {
                            // Flageolet pure overtone mode: octave (k=2, 4, 6) + 12th (k=3)
                            match k {
                                2 => 1.05,
                                3 => 0.42 * (1.0 - 0.35 * bow_pos),
                                4 => 0.28,
                                6 => 0.14,
                                1 => 0.06, // faint fundamental ghost
                                _ => 0.0,
                            }
                        }
                    };

                    if mode_gain > 1e-6 {
                        let body_h = eval_body_formant(self.preset.model, fk, sordino);
                        let shaped = (1.0 - body_mix) + body_mix * body_h;
                        harmonic_sum += sin_k * mode_gain * shaped * nyq_gain;
                    }
                }

                // Subtle vibrato-coupled amplitude shimmer
                let vib_amp = 1.0 + 0.05 * vib_sin * vib_depth * self.vib_delay_env;
                let mut voice_sig = harmonic_sum * eff_bow_vel * vib_amp * 0.42;

                // Bow-hair rosin noise shaper (band-passed rosin grit proportional to pressure & accel)
                let rosin_sig = if self.preset.play_mode != StringPlayMode::Pizzicato {
                    let (bh_fc, air_fc) = match self.preset.model {
                        StringModel::SoloViolin => (2550.0, 5200.0),
                        StringModel::SoloCello => (1350.0, 3100.0),
                    };
                    let n1 = self.rosin_bp_main.process(white, bh_fc, 2.2, SvfMode::Bp12, fs);
                    let n2 = self.rosin_bp_air.process(white, air_fc, 1.8, SvfMode::Bp12, fs);
                    let harm_air = if self.preset.play_mode == StringPlayMode::Harmonics {
                        1.45
                    } else {
                        1.0
                    };
                    let rosin_drive = self.preset.rosin_noise.clamp(0.0, 1.0)
                        * (0.30 + 0.70 * pressure)
                        * (eff_bow_vel * 0.55 + self.bow_accel_env * 1.15 + trem_bite * 0.75)
                        * harm_air;
                    (n1 * 0.75 + n2 * 0.45) * rosin_drive * 0.55
                } else {
                    // Pizzicato finger-pad click + woody spruce body-knock thump (25-50 ms)
                    let pad_fc = match self.preset.model {
                        StringModel::SoloViolin => 950.0,
                        StringModel::SoloCello => 520.0,
                    };
                    let pad = self.pizz_pad_svf.process(
                        white * self.pizz_transient_env,
                        pad_fc,
                        1.1,
                        SvfMode::Lp12,
                        fs,
                    );
                    let knock_exc = pad + white * self.pizz_knock_env * 0.42;
                    let (b_a, b_b) = match self.preset.model {
                        StringModel::SoloViolin => (277.0, 536.0),
                        StringModel::SoloCello => (100.0, 175.0),
                    };
                    let ra = self.body_transient_svf_a.process(knock_exc, b_a, 3.2, SvfMode::Bp12, fs);
                    let rb = self.body_transient_svf_b.process(knock_exc, b_b, 2.8, SvfMode::Bp12, fs);
                    (pad * 0.36 + (ra + rb) * 0.68) * 0.55
                };

                voice_sig += rosin_sig;

                // Sordino bridge mute filter (post-shaping for rosin & harmonic veil)
                if sordino > 0.005 {
                    let (notch_fc, lp_fc) = match self.preset.model {
                        StringModel::SoloViolin => (2550.0, 4800.0 - 2700.0 * sordino),
                        StringModel::SoloCello => (1350.0, 3200.0 - 1750.0 * sordino),
                    };
                    let notched = self.sordino_notch.process(voice_sig, notch_fc, 1.4, SvfMode::Notch, fs);
                    let veiled = self.sordino_lp.process(notched, lp_fc, 0.72, SvfMode::Lp12, fs);
                    voice_sig = voice_sig * (1.0 - sordino) + veiled * sordino;
                }

                voice_sig
            } else {
                0.0
            };

            // Listening Room FDN
            let (wet_l, wet_r) = self.room_fdn.process(dry_mono);
            let dry_gain = 1.0 - 0.30 * room_mix;
            let mg = self.preset.master_gain.clamp(0.0, 1.25);

            let l = (dry_mono * pan_l * dry_gain + wet_l * room_mix) * mg;
            let r = (dry_mono * pan_r * dry_gain + wet_r * room_mix) * mg;

            out_l[i] = soft_limit(self.out_dc_l.process(l));
            out_r[i] = soft_limit(self.out_dc_r.process(r));
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// 2. SympBassEngine — SYMP Bass-Class 4-Voice Physical Modeling Bass Suite
// ============================================================================

const SYMP_BASS_VOICES: usize = 4;
const BASS_WG_CAP: usize = 4096; // Supports down to ~23.5 Hz even at 96 kHz
const BASS_WG_MASK: usize = BASS_WG_CAP - 1;

/// Pre-allocated 4096-sample cubic Lagrange fractional delay line for deep bass fundamentals
/// (e.g. B0 = 30.87 Hz at 96 kHz -> 3110 samples) with zero audio-thread allocation.
#[derive(Clone)]
struct BassWaveguideLine {
    buf: Vec<f32>,
    write_idx: usize,
}

impl BassWaveguideLine {
    fn new() -> Self {
        Self {
            buf: vec![0.0; BASS_WG_CAP],
            write_idx: 0,
        }
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.write_idx = 0;
    }

    #[inline]
    fn push(&mut self, x: f32) {
        self.buf[self.write_idx] = x;
        self.write_idx = (self.write_idx + 1) & BASS_WG_MASK;
    }

    #[inline]
    fn read(&self, delay_samples: f32) -> f32 {
        let d = delay_samples.clamp(1.5, (BASS_WG_CAP - 4) as f32);
        let d_floor = d.floor();
        let int_d = d_floor as usize;
        let frac = d - d_floor;

        let base = self.write_idx.wrapping_sub(int_d);
        let xm1 = self.buf[base.wrapping_add(1) & BASS_WG_MASK];
        let x0 = self.buf[base & BASS_WG_MASK];
        let x1 = self.buf[base.wrapping_sub(1) & BASS_WG_MASK];
        let x2 = self.buf[base.wrapping_sub(2) & BASS_WG_MASK];

        let c0 = x0;
        let c1 = x1 - (1.0 / 3.0) * xm1 - 0.5 * x0 - (1.0 / 6.0) * x2;
        let c2 = 0.5 * (xm1 + x1) - x0;
        let c3 = (1.0 / 6.0) * (x2 - xm1) + 0.5 * (x0 - x1);

        ((c3 * frac + c2) * frac + c1) * frac + c0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SympBassModel {
    SplitCoil70s,
    DualCoil70s,
    FretlessStudio,
    UprightDouble,
    AluminumSlap,
}

impl SympBassModel {
    #[inline]
    pub fn is_fretless(self) -> bool {
        matches!(self, Self::FretlessStudio | Self::UprightDouble)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BassPlayStyle {
    Finger,
    Pick,
    Slap,
}

#[derive(Debug, Clone, Copy)]
pub struct BassPreset {
    pub model: SympBassModel,
    pub play_style: BassPlayStyle,
    /// Continuous pluck position in inches from bridge (`3.5..=9.0`).
    pub pluck_position_inches: f32,
    /// Continuous palm muting amount (`0.0..=1.0`).
    pub palm_mute: f32,
    /// Fret-buzz intensity (`0.0..=1.0`); ignored on `FretlessStudio` & `UprightDouble`.
    pub fret_buzz: f32,
    /// Pickup blend: `0.0` = Neck, `0.5` = Both, `1.0` = Bridge.
    pub pickup_blend: f32,
    /// Bridge piezo / acoustic body mic blend (`0.0..=1.0`).
    pub piezo_blend: f32,
    /// `true` = Active 3-band EQ preamp, `false` = Passive vintage tone circuit.
    pub eq_active: bool,
    /// EQ Low (`-1.0..=1.0`).
    pub eq_low: f32,
    /// EQ Mid (`-1.0..=1.0`).
    pub eq_mid: f32,
    /// EQ High (`-1.0..=1.0`).
    pub eq_high: f32,
    /// String age: `0.0` = bright new roundwound, `1.0` = warm broken-in flatwound.
    pub string_age: f32,
    /// tube tube preamp warmth / drive (`0.5..=3.0`).
    pub tube_drive: f32,
    /// Studio room reverb mix (`0.0..=1.0`).
    pub room_mix: f32,
    /// Master output gain (`0.0..=1.2`).
    pub master_gain: f32,
}

impl BassPreset {
    /// 70s Split-Coil Bass — authoritative split-coil punch, warm tube tube saturation, roundwound bite.
    pub fn split_coil_70s() -> Self {
        Self {
            model: SympBassModel::SplitCoil70s,
            play_style: BassPlayStyle::Finger,
            pluck_position_inches: 6.2,
            palm_mute: 0.08,
            fret_buzz: 0.28,
            pickup_blend: 0.25,
            piezo_blend: 0.05,
            eq_active: false,
            eq_low: 0.30,
            eq_mid: 0.16,
            eq_high: -0.10,
            string_age: 0.35,
            tube_drive: 1.55,
            room_mix: 0.12,
            master_gain: 0.90,
        }
    }

    /// Fretless Studio Bass — singing ebony-fingerboard mwah glide, woody bloom, zero fret buzz.
    pub fn fretless_studio() -> Self {
        Self {
            model: SympBassModel::FretlessStudio,
            play_style: BassPlayStyle::Finger,
            pluck_position_inches: 5.2,
            palm_mute: 0.0,
            fret_buzz: 0.0,
            pickup_blend: 0.68,
            piezo_blend: 0.22,
            eq_active: true,
            eq_low: 0.22,
            eq_mid: 0.36,
            eq_high: 0.08,
            string_age: 0.58,
            tube_drive: 1.35,
            room_mix: 0.20,
            master_gain: 0.90,
        }
    }

    /// Aluminum Bass — bright metallic resonant aluminum body overtones with crisp new roundwounds.
    pub fn aluminum_slap() -> Self {
        Self {
            model: SympBassModel::AluminumSlap,
            play_style: BassPlayStyle::Pick,
            pluck_position_inches: 4.4,
            palm_mute: 0.0,
            fret_buzz: 0.42,
            pickup_blend: 0.72,
            piezo_blend: 0.30,
            eq_active: true,
            eq_low: 0.24,
            eq_mid: 0.20,
            eq_high: 0.45,
            string_age: 0.08,
            tube_drive: 1.75,
            room_mix: 0.16,
            master_gain: 0.88,
        }
    }

    /// Studio Upright — deep carved spruce acoustic double bass with woody bloom & studio room air.
    pub fn upright_double() -> Self {
        Self {
            model: SympBassModel::UprightDouble,
            play_style: BassPlayStyle::Finger,
            pluck_position_inches: 7.8,
            palm_mute: 0.14,
            fret_buzz: 0.0,
            pickup_blend: 0.15,
            piezo_blend: 0.78,
            eq_active: true,
            eq_low: 0.26,
            eq_mid: 0.14,
            eq_high: -0.18,
            string_age: 0.76,
            tube_drive: 0.85,
            room_mix: 0.28,
            master_gain: 0.92,
        }
    }
}

#[derive(Clone)]
struct SympBassVoice {
    active: bool,
    held: bool,
    note: u8,
    velocity: f32,
    age: u64,
    // Pitch & fretless mwah glide
    target_freq_hz: f32,
    current_freq_hz: f32,
    mwah_bloom_env: f32,
    note_age_s: f32,
    // Waveguide & spatial comb
    str_line: BassWaveguideLine,
    pluck_comb: FracDelayLine,
    loss: LossFilter,
    disp: Allpass1,
    dc: SrDcBlocker,
    // Excitation, fret-buzz, woody body-knock, & fretless mwah shapers
    pluck_svf: CytomicSvf,
    buzz_svf: CytomicSvf,
    mwah_svf: CytomicSvf,
    knock_svf: CytomicSvf,
    pluck_remaining: usize,
    pluck_total: usize,
    comb_tail: usize,
    shimmer_env: f32,
    knock_env: f32,
    attack_click_env: f32,
    buzz_env: f32,
    energy_env: f32,
}

impl SympBassVoice {
    fn new(sample_rate: f32) -> Self {
        Self {
            active: false,
            held: false,
            note: 40,
            velocity: 0.0,
            age: 0,
            target_freq_hz: 82.41,
            current_freq_hz: 82.41,
            mwah_bloom_env: 0.0,
            note_age_s: 0.0,
            str_line: BassWaveguideLine::new(),
            pluck_comb: FracDelayLine::new(),
            loss: LossFilter::new(),
            disp: Allpass1::new(),
            dc: SrDcBlocker::new(sample_rate, 14.0),
            pluck_svf: CytomicSvf::new(),
            buzz_svf: CytomicSvf::new(),
            mwah_svf: CytomicSvf::new(),
            knock_svf: CytomicSvf::new(),
            pluck_remaining: 0,
            pluck_total: 1,
            comb_tail: 0,
            shimmer_env: 0.0,
            knock_env: 0.0,
            attack_click_env: 0.0,
            buzz_env: 0.0,
            energy_env: 0.0,
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.dc.set_sample_rate(sample_rate, 14.0);
    }

    fn clear(&mut self) {
        self.active = false;
        self.held = false;
        self.mwah_bloom_env = 0.0;
        self.note_age_s = 0.0;
        self.str_line.clear();
        self.pluck_comb.clear();
        self.loss.clear();
        self.disp.clear();
        self.dc.clear();
        self.pluck_svf.clear();
        self.buzz_svf.clear();
        self.mwah_svf.clear();
        self.knock_svf.clear();
        self.pluck_remaining = 0;
        self.comb_tail = 0;
        self.shimmer_env = 0.0;
        self.knock_env = 0.0;
        self.attack_click_env = 0.0;
        self.buzz_env = 0.0;
        self.energy_env = 0.0;
    }

    fn note_on(
        &mut self,
        note: u8,
        velocity: f32,
        age: u64,
        sample_rate: f32,
        fretless: bool,
        prev_freq_hz: Option<f32>,
    ) {
        let vel = velocity.clamp(0.05, 1.0);
        let reuse_same = self.active && self.note == note;
        if !reuse_same {
            self.str_line.clear();
            self.loss.clear();
            self.disp.clear();
            self.dc.clear();
        }
        self.active = true;
        self.held = true;
        self.note = note;
        self.velocity = vel;
        self.age = age;
        let f0 = midi_note_to_hz(note as f32).max(28.0);
        self.target_freq_hz = f0;
        if fretless {
            // Subtle fretless finger-landing pitch slide (~35 cents below or from previous note)
            self.current_freq_hz = prev_freq_hz.unwrap_or(f0 * 0.982);
        } else {
            self.current_freq_hz = f0;
        }
        let burst = ((sample_rate / f0) as usize).clamp(32, 1280);
        self.pluck_remaining = burst;
        self.pluck_total = burst;
        // Let the pluck-position comb delay line drain cleanly after burst ends
        self.comb_tail = ((sample_rate / f0) * 0.30) as usize;
        self.shimmer_env = vel;
        self.knock_env = vel;
        self.attack_click_env = vel;
        self.buzz_env = vel;
        self.energy_env = vel;
        self.mwah_bloom_env = 0.0;
        self.note_age_s = 0.0;
        self.pluck_comb.clear();
        self.pluck_svf.clear();
        self.buzz_svf.clear();
        self.mwah_svf.clear();
        self.knock_svf.clear();
    }
}

/// 3-Band Active/Passive EQ built from unconditionally stable Cytomic ZDF-SVF filters.
#[derive(Clone, Copy)]
struct BassThreeBandEq {
    low_svf: CytomicSvf,
    mid_svf: CytomicSvf,
    high_svf: CytomicSvf,
    passive_tone: CytomicSvf,
}

impl BassThreeBandEq {
    fn new() -> Self {
        Self {
            low_svf: CytomicSvf::new(),
            mid_svf: CytomicSvf::new(),
            high_svf: CytomicSvf::new(),
            passive_tone: CytomicSvf::new(),
        }
    }

    fn clear(&mut self) {
        self.low_svf.clear();
        self.mid_svf.clear();
        self.high_svf.clear();
        self.passive_tone.clear();
    }

    #[inline]
    fn process(
        &mut self,
        x: f32,
        active: bool,
        low: f32,
        mid: f32,
        high: f32,
        fs: f32,
    ) -> f32 {
        if active {
            let l = self.low_svf.process(x, 78.0, 0.72, SvfMode::Lp12, fs);
            let m = self.mid_svf.process(x, 520.0, 1.05, SvfMode::Bp12, fs);
            let h = self.high_svf.process(x, 2900.0, 0.72, SvfMode::Hp12, fs);
            x + l * low.clamp(-1.0, 1.0) * 0.95
                + m * mid.clamp(-1.0, 1.0) * 1.05
                + h * high.clamp(-1.0, 1.0) * 0.90
        } else {
            // Classic passive bass tone pot: gentle LP rolloff + subtle low-mid body shelf
            let tone_norm = (high * 0.5 + 0.5).clamp(0.0, 1.0);
            let cutoff = 850.0 + 4600.0 * tone_norm * tone_norm;
            let toned = self.passive_tone.process(x, cutoff, 0.76, SvfMode::Lp12, fs);
            let l = self.low_svf.process(toned, 85.0, 0.70, SvfMode::Lp12, fs);
            toned + l * low.clamp(-0.5, 0.6) * 0.45
        }
    }
}

pub struct SympBassEngine {
    sample_rate: f32,
    preset: BassPreset,
    voices: Vec<SympBassVoice>,
    voice_counter: u64,
    last_freq_hz: Option<f32>,
    sustain_pedal: bool,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    vib_phase: f32,
    rng: DetRng,
    // Smoothers
    pluck_pos_smooth: Smoother,
    palm_mute_smooth: Smoother,
    pickup_blend_smooth: Smoother,
    piezo_blend_smooth: Smoother,
    // Pickup magnetic coil resonance filters
    neck_coil_svf: CytomicSvf,
    bridge_coil_svf: CytomicSvf,
    piezo_hp_svf: CytomicSvf,
    // Distinct body resonators (Aluminum metallic modes / Upright spruce modes)
    body_mode_1: CytomicSvf,
    body_mode_2: CytomicSvf,
    body_mode_3: CytomicSvf,
    body_mode_4: CytomicSvf,
    // Active/Passive 3-band EQ
    eq: BassThreeBandEq,
    // Electric bass tube tube warmth & cab contour
    svt_pre: Adaa1Tanh,
    svt_pwr: Adaa1Tanh,
    svt_dc: SrDcBlocker,
    cab_hp: CytomicSvf,
    cab_bump: CytomicSvf,
    cab_lp: CytomicSvf,
    // Studio room ambience & output DC blockers
    room: Box<PlateReverb>,
    out_dc_l: SrDcBlocker,
    out_dc_r: SrDcBlocker,
}

impl SympBassEngine {
    pub fn new(sample_rate: f32, preset: BassPreset) -> Self {
        let fs = sample_rate.max(8000.0);
        let mut voices = Vec::with_capacity(SYMP_BASS_VOICES);
        for _ in 0..SYMP_BASS_VOICES {
            voices.push(SympBassVoice::new(fs));
        }
        Self {
            sample_rate: fs,
            preset,
            voices,
            voice_counter: 0,
            last_freq_hz: None,
            sustain_pedal: false,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            vib_phase: 0.0,
            rng: DetRng::new(0x4D4F_444F_4241_5332),
            pluck_pos_smooth: Smoother::new(preset.pluck_position_inches.clamp(3.5, 9.0), 10.0, fs),
            palm_mute_smooth: Smoother::new(preset.palm_mute.clamp(0.0, 1.0), 8.0, fs),
            pickup_blend_smooth: Smoother::new(preset.pickup_blend.clamp(0.0, 1.0), 10.0, fs),
            piezo_blend_smooth: Smoother::new(preset.piezo_blend.clamp(0.0, 1.0), 10.0, fs),
            neck_coil_svf: CytomicSvf::new(),
            bridge_coil_svf: CytomicSvf::new(),
            piezo_hp_svf: CytomicSvf::new(),
            body_mode_1: CytomicSvf::new(),
            body_mode_2: CytomicSvf::new(),
            body_mode_3: CytomicSvf::new(),
            body_mode_4: CytomicSvf::new(),
            eq: BassThreeBandEq::new(),
            svt_pre: Adaa1Tanh::new(),
            svt_pwr: Adaa1Tanh::new(),
            svt_dc: SrDcBlocker::new(fs, 16.0),
            cab_hp: CytomicSvf::new(),
            cab_bump: CytomicSvf::new(),
            cab_lp: CytomicSvf::new(),
            room: Box::new(PlateReverb::new(fs)),
            out_dc_l: SrDcBlocker::new(fs, 14.0),
            out_dc_r: SrDcBlocker::new(fs, 14.0),
        }
    }

    pub fn preset(&self) -> BassPreset {
        self.preset
    }

    pub fn set_preset(&mut self, preset: BassPreset) {
        self.preset = preset;
        self.pluck_pos_smooth
            .set_target(preset.pluck_position_inches.clamp(3.5, 9.0));
        self.palm_mute_smooth.set_target(preset.palm_mute.clamp(0.0, 1.0));
        self.pickup_blend_smooth
            .set_target(preset.pickup_blend.clamp(0.0, 1.0));
        self.piezo_blend_smooth
            .set_target(preset.piezo_blend.clamp(0.0, 1.0));
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let fs = sample_rate.max(8000.0);
        self.sample_rate = fs;
        for v in &mut self.voices {
            v.set_sample_rate(fs);
        }
        self.pluck_pos_smooth.set_time_ms(10.0, fs);
        self.palm_mute_smooth.set_time_ms(8.0, fs);
        self.pickup_blend_smooth.set_time_ms(10.0, fs);
        self.piezo_blend_smooth.set_time_ms(10.0, fs);
        self.svt_dc.set_sample_rate(fs, 16.0);
        self.room.set_sample_rate(fs);
        self.out_dc_l.set_sample_rate(fs, 14.0);
        self.out_dc_r.set_sample_rate(fs, 14.0);
    }

    pub fn reset(&mut self) {
        for v in &mut self.voices {
            v.clear();
        }
        self.last_freq_hz = None;
        self.sustain_pedal = false;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.vib_phase = 0.0;
        self.pluck_pos_smooth
            .reset(self.preset.pluck_position_inches.clamp(3.5, 9.0));
        self.palm_mute_smooth.reset(self.preset.palm_mute.clamp(0.0, 1.0));
        self.pickup_blend_smooth
            .reset(self.preset.pickup_blend.clamp(0.0, 1.0));
        self.piezo_blend_smooth
            .reset(self.preset.piezo_blend.clamp(0.0, 1.0));
        self.neck_coil_svf.clear();
        self.bridge_coil_svf.clear();
        self.piezo_hp_svf.clear();
        self.body_mode_1.clear();
        self.body_mode_2.clear();
        self.body_mode_3.clear();
        self.body_mode_4.clear();
        self.eq.clear();
        self.svt_pre.clear();
        self.svt_pwr.clear();
        self.svt_dc.clear();
        self.cab_hp.clear();
        self.cab_bump.clear();
        self.cab_lp.clear();
        self.room.clear();
        self.out_dc_l.clear();
        self.out_dc_r.clear();
    }

    fn release_note(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.held = false;
            }
        }
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 0.0001 {
                    self.release_note(note);
                    return;
                }
                self.voice_counter = self.voice_counter.wrapping_add(1);
                let age = self.voice_counter;
                let mut slot = 0usize;
                let mut best_score = f32::MAX;
                for (i, v) in self.voices.iter().enumerate() {
                    if !v.active {
                        slot = i;
                        break;
                    }
                    let score = if v.note == note {
                        -1.0
                    } else {
                        v.energy_env + (v.age as f32) * 1e-9
                    };
                    if score < best_score {
                        best_score = score;
                        slot = i;
                    }
                }
                let fretless = self.preset.model.is_fretless();
                let prev_f = self.last_freq_hz;
                self.voices[slot].note_on(note, velocity, age, self.sample_rate, fretless, prev_f);
                self.last_freq_hz = Some(midi_note_to_hz(note as f32).max(28.0));
            }
            SympEventKind::NoteOff { note } => {
                self.release_note(note);
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-12.0, 12.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                let v = value.clamp(0.0, 1.0);
                match cc {
                    1 => self.mod_wheel = v,
                    64 => self.sustain_pedal = v >= 0.5,
                    71 => {
                        self.preset.palm_mute = v;
                        self.palm_mute_smooth.set_target(v);
                    }
                    74 => {
                        let inches = 3.5 + 5.5 * v;
                        self.preset.pluck_position_inches = inches;
                        self.pluck_pos_smooth.set_target(inches);
                    }
                    _ => {}
                }
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.mod_wheel = self.mod_wheel.max(pressure.clamp(0.0, 1.0) * 0.6);
            }
            SympEventKind::ParamSet { id, norm } => {
                let v = norm.clamp(0.0, 1.0);
                match id {
                    ParamId::BowPosition => {
                        let inches = 3.5 + 5.5 * v;
                        self.preset.pluck_position_inches = inches;
                        self.pluck_pos_smooth.set_target(inches);
                    }
                    ParamId::StringDamping => {
                        self.preset.palm_mute = v;
                        self.palm_mute_smooth.set_target(v);
                    }
                    ParamId::RoomMix => self.preset.room_mix = v,
                    ParamId::MasterGain => self.preset.master_gain = v * 1.2,
                    _ => {}
                }
            }
            _ => {}
        }
    }

    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        let fs = self.sample_rate;
        let inv_fs = 1.0 / fs;

        let env_decay = sr_decay(0.055, fs);
        let buzz_decay = sr_decay(0.048, fs);
        let shimmer_decay = sr_decay(0.090, fs);
        let knock_decay = sr_decay(0.034, fs);
        let click_decay = sr_decay(0.0022, fs);
        let mwah_glide_a = sr_decay(0.036, fs);
        let mwah_bloom_atk = sr_decay(0.042, fs);
        let mwah_bloom_rel = sr_decay(0.42, fs);

        let is_fretless = self.preset.model.is_fretless();
        let str_age = self.preset.string_age.clamp(0.0, 1.0);

        let mut ev_idx = 0usize;

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let pluck_in = self.pluck_pos_smooth.next().clamp(3.5, 9.0);
            let palm_mute = self.palm_mute_smooth.next().clamp(0.0, 1.0);
            let pickup_blend = self.pickup_blend_smooth.next().clamp(0.0, 1.0);
            let piezo_blend = self.piezo_blend_smooth.next().clamp(0.0, 1.0);

            self.vib_phase += 4.8 * inv_fs;
            if self.vib_phase >= 1.0 {
                self.vib_phase -= 1.0;
            }
            let vib_semi = (self.vib_phase * TAU).sin() * self.mod_wheel * 0.30;

            let mut neck_bus = 0.0_f32;
            let mut bridge_bus = 0.0_f32;
            let mut piezo_bus = 0.0_f32;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }

                // Fretless mwah pitch glide vs fretted locked pitch
                if is_fretless {
                    v.current_freq_hz =
                        v.target_freq_hz + mwah_glide_a * (v.current_freq_hz - v.target_freq_hz);
                } else {
                    v.current_freq_hz = v.target_freq_hz;
                }

                let f0 = (v.current_freq_hz * 2.0_f32.powf((self.pitch_bend_semi + vib_semi) / 12.0))
                    .clamp(26.0, fs * 0.25);

                let damped = !v.held && !self.sustain_pedal;

                // Base string properties by model & string age
                let (model_bright, model_tau, model_disp) = match self.preset.model {
                    SympBassModel::SplitCoil70s => (0.76, 4.4, 0.14),
                    SympBassModel::DualCoil70s => (0.84, 4.6, 0.16),
                    SympBassModel::FretlessStudio => (0.72, 3.8, 0.10),
                    SympBassModel::UprightDouble => (0.56, 2.3, 0.07),
                    SympBassModel::AluminumSlap => (0.91, 5.4, 0.22),
                };

                // String Age (0 = bright new roundwound, 1 = warm flatwound), continuous Palm Mute %,
                // and two-stage plucked string decay (initial transient shimmer + singing sustain tail)
                v.shimmer_env *= shimmer_decay;
                v.knock_env *= knock_decay;
                v.attack_click_env *= click_decay;
                let age_bright = (model_bright - 0.30 * str_age).clamp(0.24, 0.94);
                let shimmer_boost = match self.preset.play_style {
                    BassPlayStyle::Slap => 0.12 * v.shimmer_env,
                    BassPlayStyle::Pick => 0.10 * v.shimmer_env,
                    BassPlayStyle::Finger => 0.06 * v.shimmer_env,
                };
                let muted_bright = ((age_bright + shimmer_boost) * (1.0 - 0.58 * palm_mute)).clamp(0.18, 0.96);
                let bright_48k = if damped { (muted_bright * 0.42).max(0.14) } else { muted_bright };
                let eff_bright = sr_brightness(bright_48k, fs);

                let muted_tau = model_tau * (1.0 - 0.94 * palm_mute).max(0.055);
                let eff_tau = if damped { 0.075 } else { muted_tau };
                let loop_gain = (-1.0 / (eff_tau * f0)).exp().clamp(0.84, 0.9994);
                let disp_c = (model_disp * (1.0 - 0.35 * str_age)).clamp(0.04, 0.32);

                let total_delay = (fs / f0
                    - LossFilter::phase_delay_samples(eff_bright)
                    - Allpass1::phase_delay_samples(disp_c))
                .clamp(4.0, (BASS_WG_CAP - 8) as f32);

                let raw = v.str_line.read(total_delay);
                let noise = self.rng.next_bipolar();

                // Play-style excitation burst passed through exact continuous pluck-position spatial comb:
                // `raw_exc - z^(-beta*L) * raw_exc` has exact magnitude `2 * |sin(pi * k * beta)|`.
                let comb_delay = ((pluck_in / 34.0) * total_delay).clamp(1.5, 1900.0);
                let exc = if v.pluck_remaining > 0 {
                    let frac = v.pluck_remaining as f32 / v.pluck_total.max(1) as f32;
                    let win = (PI * frac).sin();
                    v.pluck_remaining -= 1;

                    let (fc, q, amp, click_gain) = match self.preset.play_style {
                        BassPlayStyle::Finger => (
                            (1300.0 + 1350.0 * v.velocity) * (1.0 - 0.38 * str_age),
                            0.85,
                            0.96,
                            0.0,
                        ),
                        BassPlayStyle::Pick => (
                            (3600.0 + 2800.0 * v.velocity) * (1.0 - 0.30 * str_age),
                            1.18,
                            1.10,
                            0.28,
                        ),
                        BassPlayStyle::Slap => (
                            (4800.0 + 3400.0 * v.velocity) * (1.0 - 0.22 * str_age),
                            1.38,
                            1.26,
                            0.42,
                        ),
                    };

                    let click = noise * v.attack_click_env * click_gain;
                    let raw_exc = v.pluck_svf.process(
                        noise * win * v.velocity * amp + click,
                        fc.clamp(350.0, fs * 0.42),
                        q,
                        SvfMode::Lp12,
                        fs,
                    );
                    let comb_delayed = v.pluck_comb.read(comb_delay);
                    v.pluck_comb.push(raw_exc);
                    // Blend comb with gentle fundamental support so low notes remain authoritative
                    0.78 * (raw_exc - comb_delayed) + 0.22 * raw_exc
                } else if v.comb_tail > 0 {
                    // Drain the pluck-position comb delay line cleanly so spatial notches stay crisp
                    v.comb_tail -= 1;
                    let comb_delayed = v.pluck_comb.read(comb_delay);
                    v.pluck_comb.push(0.0);
                    -0.78 * comb_delayed
                } else {
                    v.pluck_comb.push(0.0);
                    0.0
                };

                // Fret-buzz nonlinearity (fretted models ONLY) vs Fretless mwah bloom
                let mut fb = v
                    .dc
                    .process(v.disp.process(v.loss.process(raw, eff_bright, loop_gain), disp_c));

                v.note_age_s += inv_fs;

                if !is_fretless {
                    let slap_boost = if self.preset.play_style == BassPlayStyle::Slap {
                        0.45
                    } else {
                        0.0
                    };
                    let buzz_amt = (self.preset.fret_buzz + slap_boost).clamp(0.0, 1.0) * v.buzz_env;
                    v.buzz_env *= buzz_decay;
                    if buzz_amt > 0.01 {
                        let thresh = (0.34 - 0.20 * buzz_amt).max(0.08);
                        if fb.abs() > thresh {
                            let excess = fb - fb.signum() * thresh;
                            let clank = v.buzz_svf.process(
                                excess * (1.6 + 2.4 * buzz_amt),
                                2850.0,
                                2.4,
                                SvfMode::Bp12,
                                fs,
                            );
                            fb = fb.signum() * thresh + excess * 0.45 + clank * 0.26 * buzz_amt;
                        }
                    }
                } else {
                    // Fretless mwah & woody bloom envelope: swells 35-90 ms after attack
                    let target_bloom = if v.note_age_s < 0.14 { v.velocity } else { 0.25 * v.velocity };
                    let bc = if target_bloom > v.mwah_bloom_env {
                        mwah_bloom_atk
                    } else {
                        mwah_bloom_rel
                    };
                    v.mwah_bloom_env = target_bloom + bc * (v.mwah_bloom_env - target_bloom);
                }

                v.str_line.push((fb + exc).clamp(-2.0, 2.0));

                // Exact magnetic pickup spatial combs: `raw - z^(-x_p * L)` gives `2*|sin(pi*k*x_p)|`
                // with no 2x comb-delay bug; bridge saddle piezo senses direct bridge force `raw`.
                let neck_d = (total_delay * 0.22).clamp(1.5, total_delay - 1.5);
                let bridge_d = (total_delay * 0.095).clamp(1.5, total_delay - 1.5);

                let mut tap_neck = 0.58 * (raw - v.str_line.read(neck_d)) + 0.24 * raw;
                let mut tap_bridge = 0.64 * (raw - v.str_line.read(bridge_d)) + 0.16 * raw;
                let mut tap_piezo = raw;

                if is_fretless {
                    // Apply singing ebony-fingerboard "mwah" formant bloom + woody body-knock thump
                    let mwah_fc = match self.preset.model {
                        SympBassModel::FretlessStudio => 720.0 + 420.0 * v.mwah_bloom_env,
                        SympBassModel::UprightDouble => 310.0 + 180.0 * v.mwah_bloom_env,
                        _ => 700.0,
                    };
                    let mwah_src = 0.5 * (tap_neck + tap_bridge);
                    let mwah_res = v.mwah_svf.process(mwah_src, mwah_fc, 2.8, SvfMode::Bp12, fs);
                    let mwah_gain = match self.preset.model {
                        SympBassModel::FretlessStudio => 0.48 * v.mwah_bloom_env,
                        SympBassModel::UprightDouble => 0.34 * v.mwah_bloom_env,
                        _ => 0.0,
                    };
                    tap_neck += mwah_res * mwah_gain;
                    tap_bridge += mwah_res * mwah_gain;
                    tap_piezo += mwah_res * mwah_gain * 0.7;

                    // Woody carved-spruce body-knock thump in first 25-50 ms on UprightDouble
                    if v.knock_env > 1e-4 {
                        let (k_fc, k_gain) = match self.preset.model {
                            SympBassModel::UprightDouble => (118.0 + 0.35 * f0, 0.36),
                            SympBassModel::FretlessStudio => (165.0 + 0.30 * f0, 0.10),
                            _ => (140.0, 0.0),
                        };
                        let knock = v.knock_svf.process(
                            noise * v.knock_env,
                            k_fc.clamp(90.0, 320.0),
                            2.2,
                            SvfMode::Bp12,
                            fs,
                        ) * k_gain;
                        tap_piezo += knock;
                        tap_neck += knock * 0.35;
                    }
                }

                neck_bus += tap_neck;
                bridge_bus += tap_bridge;
                piezo_bus += tap_piezo;

                let voice_mag = (tap_neck.abs() + tap_bridge.abs()) * 0.5;
                v.energy_env = v.energy_env * env_decay + voice_mag * (1.0 - env_decay);
                if v.pluck_remaining == 0 && !v.held && v.energy_env < 2e-5 {
                    v.active = false;
                }
            }

            // Pickup coil voicing + Neck/Bridge selector + Piezo blend
            let neck_voiced = self.neck_coil_svf.process(neck_bus, 2400.0, 0.95, SvfMode::Lp12, fs);
            let bridge_voiced = self.bridge_coil_svf.process(bridge_bus, 3900.0, 1.25, SvfMode::Lp12, fs);
            let piezo_voiced = piezo_bus
                + 0.35 * self.piezo_hp_svf.process(piezo_bus, 1800.0, 0.80, SvfMode::Hp12, fs);

            // Equal-power-like Neck <-> Bridge blend
            let mag_sig = neck_voiced * (1.0 - pickup_blend) + bridge_voiced * pickup_blend;
            let mut sig = mag_sig * (1.0 - 0.55 * piezo_blend) + piezo_voiced * piezo_blend;

            // Distinct Body Resonators per SympBassModel
            sig = match self.preset.model {
                SympBassModel::AluminumSlap => {
                    // Bright metallic resonant aluminum overtones
                    let m1 = self.body_mode_1.process(sig, 420.0, 4.5, SvfMode::Bp12, fs);
                    let m2 = self.body_mode_2.process(sig, 1180.0, 5.2, SvfMode::Bp12, fs);
                    let m3 = self.body_mode_3.process(sig, 2760.0, 4.8, SvfMode::Bp12, fs);
                    sig * 0.82 + m1 * 0.24 + m2 * 0.28 + m3 * 0.26
                }
                SympBassModel::UprightDouble => {
                    // Deep carved spruce acoustic double-bass body modes (A0, B1, chest, woody tap)
                    let a0 = self.body_mode_1.process(sig, 64.0, 3.2, SvfMode::Bp12, fs);
                    let b1 = self.body_mode_2.process(sig, 118.0, 3.4, SvfMode::Bp12, fs);
                    let chest = self.body_mode_3.process(sig, 250.0, 2.4, SvfMode::Bp12, fs);
                    let wood = self.body_mode_4.process(sig, 680.0, 2.0, SvfMode::Bp12, fs);
                    sig * 0.48 + a0 * 0.58 + b1 * 0.62 + chest * 0.40 + wood * 0.24
                }
                SympBassModel::SplitCoil70s | SympBassModel::DualCoil70s | SympBassModel::FretlessStudio => {
                    // Classic electric alder/ash body punch
                    let punch_hz = match self.preset.model {
                        SympBassModel::SplitCoil70s => 155.0,
                        SympBassModel::DualCoil70s => 220.0,
                        _ => 290.0,
                    };
                    let body_p = self.body_mode_1.process(sig, punch_hz, 1.6, SvfMode::Bp12, fs);
                    sig * 0.90 + body_p * 0.25
                }
            };

            // Active / Passive 3-Band EQ
            sig = self.eq.process(
                sig,
                self.preset.eq_active,
                self.preset.eq_low,
                self.preset.eq_mid,
                self.preset.eq_high,
                fs,
            );

            // Amp & Cab stage: tube tube warmth via Adaa1Tanh (clean acoustic preamp for UprightDouble)
            let amped = if self.preset.model == SympBassModel::UprightDouble {
                let warm = self.svt_pre.process(sig * 0.95);
                let hp = self.cab_hp.process(warm, 32.0, 0.70, SvfMode::Hp12, fs);
                self.cab_lp.process(hp, 5200.0, 0.72, SvfMode::Lp12, fs)
            } else {
                let drive = self.preset.tube_drive.clamp(0.5, 3.5);
                let pre = self.svt_pre.process(sig * drive + 0.06);
                let pwr = self.svt_pwr.process(pre * 1.15 - 0.04);
                let clean_dc = self.svt_dc.process(pwr);
                let hp = self.cab_hp.process(clean_dc, 36.0, 0.72, SvfMode::Hp12, fs);
                let bump = self.cab_bump.process(hp, 78.0, 1.15, SvfMode::Bp12, fs);
                let cab_fc = match self.preset.model {
                    SympBassModel::AluminumSlap => 5600.0,
                    SympBassModel::DualCoil70s => 4500.0,
                    _ => 3600.0,
                };
                self.cab_lp.process(hp + bump * 0.28, cab_fc, 0.78, SvfMode::Lp12, fs)
            };

            // Studio Room Plate Reverb
            let rm = self.preset.room_mix.clamp(0.0, 1.0);
            let (rl, rr) = self.room.process(amped, amped, 0.34, 0.58);
            let mg = self.preset.master_gain.clamp(0.0, 1.25);

            let l = (amped * (1.0 - 0.25 * rm) + rl * rm * 0.65) * mg;
            let r = (amped * (1.0 - 0.25 * rm) + rr * rm * 0.65) * mg;

            out_l[i] = soft_limit(self.out_dc_l.process(l));
            out_r[i] = soft_limit(self.out_dc_r.process(r));
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// Rich Factory Preset Banks & SympInstrument Control Surfaces
// ============================================================================

impl StringsPreset {
    pub fn violin_tremolo() -> Self {
        let mut p = Self::solo_violin();
        p.play_mode = StringPlayMode::Tremolo; p.bow_pressure = 0.66; p.room_mix = 0.30; p
    }
    pub fn violin_sul_ponticello() -> Self {
        let mut p = Self::solo_violin();
        p.bow_position = 0.06; p.bow_pressure = 0.36; p.rosin_noise = 0.52; p
    }
    pub fn violin_harmonics() -> Self {
        let mut p = Self::solo_violin();
        p.play_mode = StringPlayMode::Harmonics; p.bow_position = 0.20; p.room_mix = 0.38; p
    }
    pub fn cello_sordino() -> Self {
        let mut p = Self::solo_cello();
        p.sordino = 0.85; p.bow_position = 0.55; p.room_mix = 0.34; p
    }
}

const STRINGS_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Model", "Body", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(1, "Play Mode", "Artic", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(2, "Sordino", "Mute", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(3, "Bow Pressure", "Bow", 0.0, 1.0, 0.58, "", false),
    ParamSpec::new(4, "Bow Position", "Bow", 0.0, 1.0, 0.32, "", false),
    ParamSpec::new(5, "Rosin Grit", "Bow", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(6, "Vibrato Depth", "Expr", 0.0, 1.0, 0.34, "", false),
    ParamSpec::new(7, "Vibrato Rate", "Expr", 3.0, 8.0, 5.7, "Hz", false),
    ParamSpec::new(8, "Body Reso", "Body", 0.0, 1.0, 0.90, "", false),
    ParamSpec::new(9, "Portamento", "Expr", 5.0, 250.0, 42.0, "ms", false),
    ParamSpec::new(10, "Room Mix", "Space", 0.0, 1.0, 0.24, "", false),
    ParamSpec::new(11, "Master", "Out", 0.0, 1.2, 0.88, "", false),
];

const STRINGS_PRESETS: &[(&str, &str)] = &[
    ("Solo Violin", "Solo Strings"),
    ("Solo Cello", "Solo Strings"),
    ("Violin Sordino", "Muted Strings"),
    ("Cello Pizzicato", "Plucked Strings"),
    ("Violin Tremolo", "Articulation"),
    ("Violin Sul Ponticello", "Articulation"),
    ("Violin Harmonics", "Articulation"),
    ("Cello Sordino", "Muted Strings"),
];

impl SympInstrument for SympStringsEngine {
    fn instrument_id(&self) -> &'static str { "org.symp.strings" }
    fn display_name(&self) -> &'static str { "SYMP Strings" }
    fn category(&self) -> &'static str { "Strings" }
    fn param_specs(&self) -> &'static [ParamSpec] { STRINGS_PARAM_SPECS }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => match self.preset.model {
                StringModel::SoloViolin => 0.0,
                StringModel::SoloCello => 1.0,
            },
            1 => match self.preset.play_mode {
                StringPlayMode::Bow => 0.0,
                StringPlayMode::Pizzicato => 1.0,
                StringPlayMode::Tremolo => 2.0,
                StringPlayMode::Harmonics => 3.0,
            },
            2 => self.preset.sordino,
            3 => self.preset.bow_pressure,
            4 => self.preset.bow_position,
            5 => self.preset.rosin_noise,
            6 => self.preset.vibrato_depth,
            7 => self.preset.vibrato_rate_hz,
            8 => self.preset.body_mix,
            9 => self.preset.portamento_ms,
            10 => self.preset.room_mix,
            11 => self.preset.master_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = STRINGS_PARAM_SPECS.get(id as usize) else { return; };
        let v = spec.clamp(value);
        let mut p = self.preset;
        match id {
            0 => p.model = if v < 0.5 { StringModel::SoloViolin } else { StringModel::SoloCello },
            1 => p.play_mode = match v as u32 {
                0 => StringPlayMode::Bow,
                1 => StringPlayMode::Pizzicato,
                2 => StringPlayMode::Tremolo,
                _ => StringPlayMode::Harmonics,
            },
            2 => p.sordino = v,
            3 => p.bow_pressure = v,
            4 => p.bow_position = v,
            5 => p.rosin_noise = v,
            6 => p.vibrato_depth = v,
            7 => p.vibrato_rate_hz = v,
            8 => p.body_mix = v,
            9 => p.portamento_ms = v,
            10 => p.room_mix = v,
            11 => p.master_gain = v,
            _ => {}
        }
        self.set_preset(p);
    }

    fn preset_count(&self) -> usize { STRINGS_PRESETS.len() }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(STRINGS_PRESETS.len() - 1);
        let (name, category) = STRINGS_PRESETS[idx];
        PresetMeta { index: idx, name, category, author: "SYMP Factory" }
    }
    fn load_preset(&mut self, index: usize) {
        let p = match index.min(STRINGS_PRESETS.len() - 1) {
            0 => StringsPreset::solo_violin(),
            1 => StringsPreset::solo_cello(),
            2 => StringsPreset::violin_sordino(),
            3 => StringsPreset::cello_pizzicato(),
            4 => StringsPreset::violin_tremolo(),
            5 => StringsPreset::violin_sul_ponticello(),
            6 => StringsPreset::violin_harmonics(),
            _ => StringsPreset::cello_sordino(),
        };
        self.set_preset(p);
    }
    fn set_sample_rate(&mut self, sr: f32) { SympStringsEngine::set_sample_rate(self, sr); }
    fn reset(&mut self) { SympStringsEngine::reset(self); }
    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympStringsEngine::process(self, events, out_l, out_r);
    }
}

impl BassPreset {
    pub fn dual_coil_70s() -> Self {
        let mut p = Self::split_coil_70s();
        p.model = SympBassModel::DualCoil70s; p.pickup_blend = 0.62;
        p.eq_low = 0.24; p.eq_mid = -0.18; p.eq_high = 0.28; p.string_age = 0.15; p
    }
    pub fn punk_pick_drive() -> Self {
        let mut p = Self::split_coil_70s();
        p.play_style = BassPlayStyle::Pick; p.pluck_position_inches = 4.2;
        p.fret_buzz = 0.55; p.tube_drive = 2.65; p.eq_mid = 0.35; p.eq_high = 0.30; p
    }
    pub fn funk_slap_modern() -> Self {
        let mut p = Self::dual_coil_70s();
        p.play_style = BassPlayStyle::Slap; p.eq_active = true;
        p.eq_low = 0.48; p.eq_mid = -0.35; p.eq_high = 0.52; p.fret_buzz = 0.72; p
    }
    pub fn motown_flatwound() -> Self {
        let mut p = Self::split_coil_70s();
        p.palm_mute = 0.42; p.string_age = 0.92; p.eq_low = 0.42; p.eq_high = -0.45;
        p.tube_drive = 1.35; p
    }
    pub fn dub_reggae_sub() -> Self {
        let mut p = Self::split_coil_70s();
        p.pluck_position_inches = 8.4; p.palm_mute = 0.30; p.string_age = 0.85;
        p.eq_low = 0.68; p.eq_mid = -0.25; p.eq_high = -0.65; p
    }
    pub fn jazz_upright_walk() -> Self {
        let mut p = Self::upright_double();
        p.piezo_blend = 0.78; p.room_mix = 0.28; p.eq_low = 0.30; p.eq_mid = 0.18; p
    }
}

const BASS_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Model", "Bass", 0.0, 4.0, 0.0, "", true),
    ParamSpec::new(1, "Play Style", "Play", 0.0, 2.0, 0.0, "", true),
    ParamSpec::new(2, "Pluck Position", "Play", 3.5, 9.0, 6.2, "in", false),
    ParamSpec::new(3, "Palm Mute", "Play", 0.0, 1.0, 0.08, "", false),
    ParamSpec::new(4, "Fret Buzz", "String", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(5, "Pickup Blend", "Elec", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(6, "Piezo / Mic", "Elec", 0.0, 1.0, 0.05, "", false),
    ParamSpec::new(7, "Active EQ", "EQ", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(8, "Bass EQ", "EQ", -1.0, 1.0, 0.30, "", false),
    ParamSpec::new(9, "Mid EQ", "EQ", -1.0, 1.0, 0.16, "", false),
    ParamSpec::new(10, "Treble EQ", "EQ", -1.0, 1.0, -0.10, "", false),
    ParamSpec::new(11, "String Age", "String", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(12, "Tube Drive", "Amp", 0.5, 3.0, 1.55, "x", false),
    ParamSpec::new(13, "Room Mix", "Space", 0.0, 1.0, 0.12, "", false),
    ParamSpec::new(14, "Master", "Out", 0.0, 1.2, 0.90, "", false),
];

const BASS_PRESETS: &[(&str, &str)] = &[
    ("Split-Coil 70s", "Electric Bass"),
    ("Fretless Studio", "Fretless Bass"),
    ("Aluminum Slap", "Modern Bass"),
    ("Upright Double", "Acoustic Bass"),
    ("Dual-Coil 70s", "Electric Bass"),
    ("Punk Pick Drive", "Rock Bass"),
    ("Funk Slap Modern", "Funk Bass"),
    ("Soul Flatwound", "Vintage Bass"),
    ("Dub Reggae Sub", "Sub Bass"),
    ("Jazz Upright Walk", "Acoustic Bass"),
];

impl SympInstrument for SympBassEngine {
    fn instrument_id(&self) -> &'static str { "org.symp.bass" }
    fn display_name(&self) -> &'static str { "SYMP Bass" }
    fn category(&self) -> &'static str { "Bass" }
    fn param_specs(&self) -> &'static [ParamSpec] { BASS_PARAM_SPECS }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => match self.preset.model {
                SympBassModel::SplitCoil70s => 0.0,
                SympBassModel::DualCoil70s => 1.0,
                SympBassModel::FretlessStudio => 2.0,
                SympBassModel::UprightDouble => 3.0,
                SympBassModel::AluminumSlap => 4.0,
            },
            1 => match self.preset.play_style {
                BassPlayStyle::Finger => 0.0,
                BassPlayStyle::Pick => 1.0,
                BassPlayStyle::Slap => 2.0,
            },
            2 => self.preset.pluck_position_inches,
            3 => self.preset.palm_mute,
            4 => self.preset.fret_buzz,
            5 => self.preset.pickup_blend,
            6 => self.preset.piezo_blend,
            7 => if self.preset.eq_active { 1.0 } else { 0.0 },
            8 => self.preset.eq_low,
            9 => self.preset.eq_mid,
            10 => self.preset.eq_high,
            11 => self.preset.string_age,
            12 => self.preset.tube_drive,
            13 => self.preset.room_mix,
            14 => self.preset.master_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = BASS_PARAM_SPECS.get(id as usize) else { return; };
        let v = spec.clamp(value);
        let mut p = self.preset;
        match id {
            0 => p.model = match v as u32 {
                0 => SympBassModel::SplitCoil70s,
                1 => SympBassModel::DualCoil70s,
                2 => SympBassModel::FretlessStudio,
                3 => SympBassModel::UprightDouble,
                _ => SympBassModel::AluminumSlap,
            },
            1 => p.play_style = match v as u32 {
                0 => BassPlayStyle::Finger,
                1 => BassPlayStyle::Pick,
                _ => BassPlayStyle::Slap,
            },
            2 => p.pluck_position_inches = v,
            3 => p.palm_mute = v,
            4 => p.fret_buzz = v,
            5 => p.pickup_blend = v,
            6 => p.piezo_blend = v,
            7 => p.eq_active = v >= 0.5,
            8 => p.eq_low = v,
            9 => p.eq_mid = v,
            10 => p.eq_high = v,
            11 => p.string_age = v,
            12 => p.tube_drive = v,
            13 => p.room_mix = v,
            14 => p.master_gain = v,
            _ => {}
        }
        self.set_preset(p);
    }

    fn preset_count(&self) -> usize { BASS_PRESETS.len() }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(BASS_PRESETS.len() - 1);
        let (name, category) = BASS_PRESETS[idx];
        PresetMeta { index: idx, name, category, author: "SYMP Factory" }
    }
    fn load_preset(&mut self, index: usize) {
        let p = match index.min(BASS_PRESETS.len() - 1) {
            0 => BassPreset::split_coil_70s(),
            1 => BassPreset::fretless_studio(),
            2 => BassPreset::aluminum_slap(),
            3 => BassPreset::upright_double(),
            4 => BassPreset::dual_coil_70s(),
            5 => BassPreset::punk_pick_drive(),
            6 => BassPreset::funk_slap_modern(),
            7 => BassPreset::motown_flatwound(),
            8 => BassPreset::dub_reggae_sub(),
            _ => BassPreset::jazz_upright_walk(),
        };
        self.set_preset(p);
    }
    fn set_sample_rate(&mut self, sr: f32) { SympBassEngine::set_sample_rate(self, sr); }
    fn reset(&mut self) { SympBassEngine::reset(self); }
    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympBassEngine::process(self, events, out_l, out_r);
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn render_strings(
        fs: f32,
        preset: StringsPreset,
        note: u8,
        blocks: usize,
    ) -> (f32, f32, Vec<f32>, Vec<f32>) {
        let mut eng = SympStringsEngine::new(fs, preset);
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note,
                velocity: 0.88,
            },
        }];
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];
        let mut cap_l = Vec::with_capacity(blocks * 64);
        let mut cap_r = Vec::with_capacity(blocks * 64);
        let mut peak = 0.0_f32;
        let mut energy = 0.0_f32;

        for b in 0..blocks {
            let evs: &[SympEvent] = if b == 0 { &note_on } else { &[] };
            eng.process(evs, &mut out_l, &mut out_r);
            for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                assert!(l.is_finite() && r.is_finite(), "Non-finite SYMP sample!");
                peak = peak.max(l.abs()).max(r.abs());
                energy += l * l + r * r;
                cap_l.push(l);
                cap_r.push(r);
            }
        }
        let rms = (energy / (blocks as f32 * 128.0)).sqrt();
        (rms, peak, cap_l, cap_r)
    }

    fn render_bass(
        fs: f32,
        preset: BassPreset,
        note: u8,
        blocks: usize,
    ) -> (f32, f32, Vec<f32>, Vec<f32>) {
        let mut eng = SympBassEngine::new(fs, preset);
        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note,
                velocity: 0.90,
            },
        }];
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];
        let mut cap_l = Vec::with_capacity(blocks * 64);
        let mut cap_r = Vec::with_capacity(blocks * 64);
        let mut peak = 0.0_f32;
        let mut energy = 0.0_f32;

        for b in 0..blocks {
            let evs: &[SympEvent] = if b == 0 { &note_on } else { &[] };
            eng.process(evs, &mut out_l, &mut out_r);
            for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                assert!(l.is_finite() && r.is_finite(), "Non-finite SYMP BASS sample!");
                peak = peak.max(l.abs()).max(r.abs());
                energy += l * l + r * r;
                cap_l.push(l);
                cap_r.push(r);
            }
        }
        let rms = (energy / (blocks as f32 * 128.0)).sqrt();
        (rms, peak, cap_l, cap_r)
    }

    #[test]
    fn strings_all_presets_and_modes_audible_and_bounded() {
        let cases = [
            (StringsPreset::solo_violin(), 69),
            (StringsPreset::solo_cello(), 48),
            (StringsPreset::violin_sordino(), 72),
            (StringsPreset::cello_pizzicato(), 43),
        ];
        for (preset, note) in cases {
            let (rms, peak, _, _) = render_strings(48_000.0, preset, note, 250);
            assert!(rms > 0.015, "SYMP preset {:?}/{:?} too quiet: rms={rms}", preset.model, preset.play_mode);
            assert!(peak <= 1.0, "SYMP limiter violated: peak={peak}");
        }

        // Also test Tremolo and Harmonics play modes explicitly
        let mut trem = StringsPreset::solo_violin();
        trem.play_mode = StringPlayMode::Tremolo;
        let (rms_t, peak_t, _, _) = render_strings(48_000.0, trem, 69, 250);
        assert!(rms_t > 0.015 && peak_t <= 1.0);

        let mut harm = StringsPreset::solo_cello();
        harm.play_mode = StringPlayMode::Harmonics;
        let (rms_h, peak_h, _, _) = render_strings(48_000.0, harm, 48, 250);
        assert!(rms_h > 0.015 && peak_h <= 1.0);
    }

    #[test]
    fn strings_bit_deterministic_and_96khz_invariant() {
        let (_, _, l1, r1) = render_strings(48_000.0, StringsPreset::solo_violin(), 69, 120);
        let (_, _, l2, r2) = render_strings(48_000.0, StringsPreset::solo_violin(), 69, 120);
        assert_eq!(l1, l2, "SYMP left channel non-deterministic");
        assert_eq!(r1, r2, "SYMP right channel non-deterministic");

        let (rms_96, peak_96, _, _) = render_strings(96_000.0, StringsPreset::solo_cello(), 48, 400);
        assert!(rms_96 > 0.015 && peak_96 <= 1.0, "SYMP 96kHz failed: rms={rms_96}, peak={peak_96}");
    }

    #[test]
    fn symp_bass_all_presets_models_and_styles_audible_and_bounded() {
        let presets = [
            BassPreset::split_coil_70s(),
            BassPreset::fretless_studio(),
            BassPreset::aluminum_slap(),
            BassPreset::upright_double(),
        ];
        for preset in presets {
            let (rms, peak, _, _) = render_bass(48_000.0, preset, 36, 200);
            assert!(rms > 0.015, "SYMP BASS preset {:?} too quiet: rms={rms}", preset.model);
            assert!(peak <= 1.0, "SYMP BASS limiter violated: peak={peak}");
        }

        // Also test DualCoil70s + Slap style explicitly
        let mut jslap = BassPreset::split_coil_70s();
        jslap.model = SympBassModel::DualCoil70s;
        jslap.play_style = BassPlayStyle::Slap;
        jslap.eq_active = true;
        let (rms_j, peak_j, _, _) = render_bass(48_000.0, jslap, 40, 200);
        assert!(rms_j > 0.015 && peak_j <= 1.0);
    }

    #[test]
    fn symp_bass_bit_deterministic_and_96khz_low_b0() {
        let (_, _, l1, r1) = render_bass(48_000.0, BassPreset::split_coil_70s(), 36, 120);
        let (_, _, l2, r2) = render_bass(48_000.0, BassPreset::split_coil_70s(), 36, 120);
        assert_eq!(l1, l2, "SYMP BASS left channel non-deterministic");
        assert_eq!(r1, r2, "SYMP BASS right channel non-deterministic");

        // Test low B0 (MIDI 23 = 30.87 Hz) at 96 kHz
        let (rms_96, peak_96, _, _) = render_bass(96_000.0, BassPreset::upright_double(), 23, 350);
        assert!(rms_96 > 0.010 && peak_96 <= 1.0, "SYMP BASS 96kHz B0 failed: rms={rms_96}, peak={peak_96}");
    }
}
