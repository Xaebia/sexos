//! Clean-room, zero-dependency, pure-Rust Historical/Funk Keys & Orchestral
//! Mallets Physical Modeling Engine.
//!
//! Models eight reference-calibrated acoustic and electromechanical instruments
//! using coupled-form complex-phasor modal banks with two-stage decay,
//! velocity-shortened Hertzian/pluck/pad exciters, coupled Helmholtz/kettle/gourd
//! resonators, magnetic pickup comb-filtering & flux nonlinearity, mechanical
//! jack-return & damper-release transients, 5-domain deterministic [`Wear`], and
//! [`StageAmbience`]:
//!
//! - [`HistoricKeyKind::PianetT`] — Hohner Pianet T (Orion): silicone sticky-pad
//!   plucked steel reeds over passive electromagnetic pickups, warm reed bloom,
//!   and optical tremolo.
//! - [`HistoricKeyKind::Harpsichord`] — French double-manual harpsichord:
//!   quill-plucked 8' + 4' octave coupler choirs, buff/lute stop, spruce
//!   soundboard formants, and mechanical jack-return release thump.
//! - [`HistoricKeyKind::Clavinet`] — Funk Clavinet D6: rubber-tangent struck
//!   strings with pitch-snap, dual magnetic pickup comb-filtering, rocker EQ,
//!   and staccato yarn-damper release click.
//! - [`HistoricKeyKind::Timpani`] — Orchestral copper kettledrums: kettle-coupled
//!   circular membrane harmonic modes (`0.84, 1.00, 1.50, 1.98, 2.44, 2.91`),
//!   copper air-cavity resonance, and real-time pedal glissando.
//! - [`HistoricKeyKind::Xylophone`] — Concert rosewood xylophone: arch-cut bar
//!   modes tuned to the classic twelfth (`1 : 3 : 6`) with crisp hard-mallet
//!   wood knock and fast rosewood internal damping.
//! - [`HistoricKeyKind::Glockenspiel`] — Orchestral steel glockenspiel:
//!   non-undercut Euler-Bernoulli steel bar modes (`1 : 2.76 : 5.40 : 8.93`)
//!   with crystalline metallic ping and long singing shimmer.
//! - [`HistoricKeyKind::Kalimba`] — African kalimba / mbira: thumb-plucked
//!   clamped-free steel tines coupled to a wooden gourd Helmholtz resonator and
//!   amplitude-gated mirliton/shell metallic buzz.
//! - [`HistoricKeyKind::Handpan`] — Handpan / Hang drum: harmonic-tuned nitrided
//!   steel dome (`1 : 2 : 3`), gentle sympathetic dome crosstalk, and deep
//!   Helmholtz *gu* chamber resonance.

use std::f64::consts::PI;

use crate::dsp::{Biquad, DcBlocker, OnePole, Rng, TWO_PI};
use crate::instrument::{ControlGroup, ControlSpec, PmsInstrument};
use crate::reverb::StageAmbience;
use crate::wear::{Wear, WearDomain};

const MAX_VOICES: usize = 16;
const MAX_MODES: usize = 16;
const CTRL_BLOCK: usize = 32;

/// The eight historical/funk keyboard and orchestral/world mallet models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HistoricKeyKind {
    /// Hohner Pianet T: sticky-pad plucked steel reeds + electromagnetic pickup.
    PianetT,
    /// French double-manual harpsichord: 8' + 4' quill-plucked choirs + lute stop.
    Harpsichord,
    /// Hohner Clavinet D6: rubber-tangent struck strings + dual magnetic pickups.
    Clavinet,
    /// Orchestral copper timpani: kettle-coupled circular membrane + pedal gliss.
    Timpani,
    /// Concert rosewood xylophone: hard-mallet 1:3:6 bright orchestral bars.
    Xylophone,
    /// Orchestral glockenspiel: crystalline high steel bar modes.
    Glockenspiel,
    /// African kalimba / mbira: plucked steel tines + gourd resonance & buzz.
    Kalimba,
    /// Handpan / Hang drum: harmonic 1:2:3 steel dome + deep Helmholtz gu chamber.
    Handpan,
}

impl HistoricKeyKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::PianetT => "pianet_t",
            Self::Harpsichord => "harpsichord",
            Self::Clavinet => "clavinet",
            Self::Timpani => "timpani",
            Self::Xylophone => "xylophone",
            Self::Glockenspiel => "glockenspiel",
            Self::Kalimba => "kalimba",
            Self::Handpan => "handpan",
        }
    }
}

/// Static control table for [`HistoricKeySynth`]. Order is the NRPN index.
pub static CONTROLS: &[ControlSpec] = &[
    ControlSpec::new("hardness", "Hardness / Pluck", ControlGroup::Excitation, Some(70)),
    ControlSpec::new("brightness", "Brightness / Pickup", ControlGroup::Resonator, Some(74)),
    ControlSpec::new("coupler_4ft", "4' Coupler / Dual Pickup", ControlGroup::Mechanics, Some(21)),
    ControlSpec::new("damping", "Damping / Lute Stop", ControlGroup::Resonator, Some(22)),
    ControlSpec::new("pedal_gliss", "Pedal Glissando", ControlGroup::Performance, Some(23)),
    ControlSpec::new("buzz_tine", "Tine Buzz / Jack Click", ControlGroup::Mechanics, Some(24)),
    ControlSpec::new("tremolo", "Tremolo Depth", ControlGroup::Performance, Some(1)),
    ControlSpec::new("tremolo_rate", "Tremolo Rate", ControlGroup::Performance, Some(25)),
    ControlSpec::new("resonator", "Body / Cavity Resonator", ControlGroup::Resonator, Some(26)),
    ControlSpec::new("room", "Room", ControlGroup::Space, Some(91)),
    ControlSpec::new("room_size", "Room Size", ControlGroup::Space, Some(90)),
    ControlSpec::new("volume", "Volume", ControlGroup::Performance, Some(7)),
];

/// Normalized 0..1 control parameters for [`HistoricKeySynth`].
#[derive(Clone, Copy, Debug)]
pub struct HistoricKeyParams {
    pub hardness: f64,
    pub brightness: f64,
    pub coupler_4ft: f64,
    pub damping: f64,
    pub pedal_gliss: f64,
    pub buzz_tine: f64,
    pub tremolo: f64,
    pub tremolo_rate: f64,
    pub resonator: f64,
    pub room: f64,
    pub room_size: f64,
    pub volume: f64,
}

impl HistoricKeyParams {
    pub fn defaults_for(kind: HistoricKeyKind) -> Self {
        match kind {
            HistoricKeyKind::PianetT => Self {
                hardness: 0.48,
                brightness: 0.44,
                coupler_4ft: 0.0,
                damping: 0.18,
                pedal_gliss: 0.0,
                buzz_tine: 0.16,
                tremolo: 0.18,
                tremolo_rate: 0.46,
                resonator: 0.56,
                room: 0.20,
                room_size: 0.42,
                volume: 0.72,
            },
            HistoricKeyKind::Harpsichord => Self {
                hardness: 0.68,
                brightness: 0.64,
                coupler_4ft: 0.42,
                damping: 0.14,
                pedal_gliss: 0.0,
                buzz_tine: 0.48,
                tremolo: 0.0,
                tremolo_rate: 0.40,
                resonator: 0.68,
                room: 0.30,
                room_size: 0.54,
                volume: 0.80,
            },
            HistoricKeyKind::Clavinet => Self {
                hardness: 0.72,
                brightness: 0.68,
                coupler_4ft: 0.48,
                damping: 0.16,
                pedal_gliss: 0.0,
                buzz_tine: 0.34,
                tremolo: 0.28,
                tremolo_rate: 0.30,
                resonator: 0.58,
                room: 0.16,
                room_size: 0.38,
                volume: 0.76,
            },
            HistoricKeyKind::Timpani => Self {
                hardness: 0.48,
                brightness: 0.36,
                coupler_4ft: 0.0,
                damping: 0.20,
                pedal_gliss: 0.28,
                buzz_tine: 0.0,
                tremolo: 0.0,
                tremolo_rate: 0.40,
                resonator: 0.78,
                room: 0.42,
                room_size: 0.66,
                volume: 0.82,
            },
            HistoricKeyKind::Xylophone => Self {
                hardness: 0.82,
                brightness: 0.68,
                coupler_4ft: 0.0,
                damping: 0.32,
                pedal_gliss: 0.0,
                buzz_tine: 0.0,
                tremolo: 0.0,
                tremolo_rate: 0.40,
                resonator: 0.34,
                room: 0.22,
                room_size: 0.44,
                volume: 0.66,
            },
            HistoricKeyKind::Glockenspiel => Self {
                hardness: 0.82,
                brightness: 0.76,
                coupler_4ft: 0.0,
                damping: 0.12,
                pedal_gliss: 0.0,
                buzz_tine: 0.0,
                tremolo: 0.0,
                tremolo_rate: 0.40,
                resonator: 0.36,
                room: 0.36,
                room_size: 0.58,
                volume: 0.78,
            },
            HistoricKeyKind::Kalimba => Self {
                hardness: 0.54,
                brightness: 0.48,
                coupler_4ft: 0.0,
                damping: 0.16,
                pedal_gliss: 0.0,
                buzz_tine: 0.32,
                tremolo: 0.0,
                tremolo_rate: 0.40,
                resonator: 0.78,
                room: 0.20,
                room_size: 0.40,
                volume: 0.66,
            },
            HistoricKeyKind::Handpan => Self {
                hardness: 0.36,
                brightness: 0.30,
                coupler_4ft: 0.22,
                damping: 0.16,
                pedal_gliss: 0.0,
                buzz_tine: 0.0,
                tremolo: 0.0,
                tremolo_rate: 0.40,
                resonator: 0.74,
                room: 0.34,
                room_size: 0.58,
                volume: 0.82,
            },
        }
    }
}

/// One complex-phasor modal resonator with two-stage decay and smooth frequency glide.
#[derive(Clone, Copy, Default)]
struct ModalOsc {
    re: f64,
    im: f64,
    cos_w: f64,
    sin_w: f64,
    freq: f64,
    target_freq: f64,
    ratio: f64,
    r_fast: f64,
    r_slow: f64,
    r_rel: f64,
    gain: f64,
    stage_mix: f64,
    active: bool,
}

impl ModalOsc {
    #[inline]
    fn configure(
        &mut self,
        fs: f64,
        base_f0: f64,
        ratio: f64,
        t60_fast: f64,
        t60_slow: f64,
        t60_rel: f64,
        gain: f64,
        initial_energy: f64,
        phase: f64,
    ) {
        let freq = base_f0 * ratio;
        if freq < 18.0 || freq > fs * 0.465 || gain.abs() < 1e-6 {
            self.active = false;
            self.re = 0.0;
            self.im = 0.0;
            return;
        }
        let w = TWO_PI * freq / fs;
        self.freq = freq;
        self.target_freq = freq;
        self.ratio = ratio;
        self.cos_w = w.cos();
        self.sin_w = w.sin();
        self.r_fast = (-6.907755 / (t60_fast.max(0.012) * fs)).exp();
        self.r_slow = (-6.907755 / (t60_slow.max(0.03) * fs)).exp();
        self.r_rel = (-6.907755 / (t60_rel.max(0.012) * fs)).exp();
        self.gain = gain;
        self.stage_mix = 1.0;
        self.re = initial_energy * phase.cos();
        self.im = initial_energy * phase.sin();
        self.active = true;
    }

    #[inline]
    fn retune(&mut self, fs: f64, new_freq: f64) {
        let f = new_freq.clamp(18.0, fs * 0.465);
        self.freq = f;
        let w = TWO_PI * f / fs;
        self.cos_w = w.cos();
        self.sin_w = w.sin();
    }

    #[inline]
    fn step(&mut self, exc: f64, released: bool, stage_decay: f64) -> f64 {
        if !self.active {
            return 0.0;
        }
        self.stage_mix *= stage_decay;
        let r = if released {
            self.r_rel
        } else {
            self.r_slow + (self.r_fast - self.r_slow) * self.stage_mix
        };
        let nr = r * (self.re * self.cos_w - self.im * self.sin_w) + exc * self.gain;
        let ni = r * (self.re * self.sin_w + self.im * self.cos_w);
        self.re = nr;
        self.im = ni;
        nr
    }
}

/// Coupled Helmholtz / gourd / kettle / *gu* chamber 2nd-order modal resonator.
#[derive(Clone, Copy, Default)]
struct CavityResonator {
    re: f64,
    im: f64,
    cos_w: f64,
    sin_w: f64,
    r: f64,
    gain: f64,
    active: bool,
}

impl CavityResonator {
    fn configure(&mut self, fs: f64, freq: f64, t60: f64, gain: f64) {
        let f = freq.clamp(35.0, fs * 0.42);
        let w = TWO_PI * f / fs;
        self.cos_w = w.cos();
        self.sin_w = w.sin();
        self.r = (-6.907755 / (t60.max(0.03) * fs)).exp();
        self.gain = gain;
        self.active = gain > 1e-5;
    }

    fn clear(&mut self) {
        self.re = 0.0;
        self.im = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        if !self.active {
            return 0.0;
        }
        let nr = self.r * (self.re * self.cos_w - self.im * self.sin_w) + x * self.gain;
        let ni = self.r * (self.re * self.sin_w + self.im * self.cos_w);
        self.re = nr;
        self.im = ni;
        nr
    }
}

/// Zero-delay-feedback (Cytomic TPT) 2-pole resonant State-Variable Auto-Wah
/// filter with fast-attack / musical-decay keystroke envelope follower.
#[derive(Clone, Copy, Default)]
struct SvfAutoWah {
    ic1eq: f64,
    ic2eq: f64,
    env: f64,
    env_atk: f64,
    env_dec: f64,
    env_target: f64,
    lfo_phase: f64,
    lfo_inc: f64,
    lfo_depth: f64,
    f_min: f64,
    f_max: f64,
    q: f64,
    bp_mix: f64,
    dry_mix: f64,
    active: bool,
}

impl SvfAutoWah {
    fn clear(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
        self.env = 0.0;
        self.env_target = 0.0;
        self.lfo_phase = 0.0;
        self.active = false;
    }

    #[allow(clippy::too_many_arguments)]
    fn trigger(
        &mut self,
        fs: f64,
        f_min: f64,
        f_max: f64,
        q: f64,
        atk_ms: f64,
        dec_ms: f64,
        peak_env: f64,
        lfo_hz: f64,
        lfo_depth: f64,
    ) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
        self.env = peak_env * 0.65;
        self.env_target = peak_env;
        self.env_atk = 1.0 - (-1.0 / (atk_ms.max(0.5) * 0.001 * fs)).exp();
        self.env_dec = (-1.0 / (dec_ms.max(20.0) * 0.001 * fs)).exp();
        self.lfo_phase = 0.25 * PI; // start near crest for immediate funk wah bite
        self.lfo_inc = TWO_PI * lfo_hz / fs;
        self.lfo_depth = lfo_depth.clamp(0.0, 0.65);
        self.f_min = f_min.clamp(200.0, fs * 0.35);
        self.f_max = f_max.clamp(self.f_min + 100.0, fs * 0.40);
        self.q = q.clamp(1.2, 6.5);
        self.bp_mix = 0.50;
        self.dry_mix = 0.14;
        self.active = true;
    }

    #[inline]
    fn process(&mut self, fs: f64, x: f64) -> f64 {
        if !self.active {
            return x;
        }
        // Fast attack to keystroke peak, then smooth musical decay + subtle audio tracking
        if self.env_target > 0.01 {
            self.env += (self.env_target - self.env) * self.env_atk;
            if self.env >= self.env_target * 0.94 {
                self.env_target = 0.0;
            }
        } else {
            let track = (x.abs() * 2.2).min(0.65);
            self.env = (self.env * self.env_dec).max(track * 0.35 + self.env * self.env_dec * 0.65);
        }

        // Optional musical auto-wah LFO sway (classic funk wah-wah pedal motion)
        self.lfo_phase += self.lfo_inc;
        if self.lfo_phase >= TWO_PI {
            self.lfo_phase -= TWO_PI;
        }
        let lfo = 0.5 + 0.5 * self.lfo_phase.cos();
        let mod_pos = (self.env * (1.0 - 0.35 * self.lfo_depth) + lfo * self.lfo_depth).clamp(0.0, 1.0);

        // Exponential frequency sweep (perceptually musical wah)
        let fc = (self.f_min * (self.f_max / self.f_min).powf(mod_pos)).clamp(180.0, fs * 0.42);
        let g = (PI * fc / fs).tan();
        let k = 1.0 / self.q;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;

        let v3 = x - self.ic2eq;
        let v1 = a1 * self.ic1eq + a2 * v3;
        let v2 = self.ic2eq + a2 * self.ic1eq + a3 * v3;
        self.ic1eq = 2.0 * v1 - self.ic1eq;
        self.ic2eq = 2.0 * v2 - self.ic2eq;

        // Bandpass (v1) + Lowpass (v2) blend with Q-compensated gain + subtle dry transient
        let bp = v1 * (1.0 + 0.35 * self.q);
        let lp = v2;
        let wet = self.bp_mix * bp + (1.0 - self.bp_mix) * lp;
        wet * (1.0 - self.dry_mix) + x * self.dry_mix
    }
}

/// One polyphonic voice.
#[derive(Clone)]
struct Voice {
    active: bool,
    note: u8,
    age: u64,
    vel: f64,
    base_f0: f64,
    cur_f0: f64,
    target_f0: f64,
    pitch_snap_cents: f64,
    pitch_snap_decay: f64,
    released: bool,
    sustained: bool,
    note_bend_semi: f64,
    note_timbre: f64,
    poly_press: f64,
    pan_l: f64,
    pan_r: f64,

    // Modal bank
    modes: [ModalOsc; MAX_MODES],
    mode_count: usize,
    stage_decay: f64,

    // Contact / pluck exciter pulse
    pulse_pos: usize,
    pulse_len: usize,
    pulse_amp: f64,
    noise_amp: f64,
    noise_env: f64,
    noise_decay: f64,
    noise_bp: Biquad,
    direct_noise_mix: f64,

    // Mechanical release transient (harpsichord jack-return / clavinet damper)
    rel_env: f64,
    rel_decay: f64,
    rel_amp: f64,
    rel_bp: Biquad,

    // Coupled cavity resonator (kettle / gourd / gu)
    cavity: CavityResonator,
    cavity_mix: f64,

    // Clavinet pickup comb + Auto-Wah SVF + nonlinearity & Kalimba buzz
    comb_buf: [f64; 32],
    comb_pos: usize,
    comb_delay: usize,
    comb_mix: f64,
    autowah: SvfAutoWah,
    pickup_drive: f64,
    buzz_amount: f64,
    buzz_bp: Biquad,
    env_track: f64,

    // Wear per-voice cached offsets
    wear_noise_gain: f64,
    rng: Rng,
}

impl Voice {
    fn new(fs: f64, seed: u64) -> Self {
        Self {
            active: false,
            note: 60,
            age: 0,
            vel: 0.0,
            base_f0: 261.63,
            cur_f0: 261.63,
            target_f0: 261.63,
            pitch_snap_cents: 0.0,
            pitch_snap_decay: 0.995,
            released: false,
            sustained: false,
            note_bend_semi: 0.0,
            note_timbre: 0.5,
            poly_press: 0.0,
            pan_l: 0.7071,
            pan_r: 0.7071,
            modes: [ModalOsc::default(); MAX_MODES],
            mode_count: 0,
            stage_decay: 0.9995,
            pulse_pos: 0,
            pulse_len: 1,
            pulse_amp: 0.0,
            noise_amp: 0.0,
            noise_env: 0.0,
            noise_decay: 0.99,
            noise_bp: Biquad::bandpass_peak(fs, 2000.0, 1.2),
            direct_noise_mix: 0.0,
            rel_env: 0.0,
            rel_decay: 0.99,
            rel_amp: 0.0,
            rel_bp: Biquad::bandpass_peak(fs, 900.0, 1.5),
            cavity: CavityResonator::default(),
            cavity_mix: 0.0,
            comb_buf: [0.0; 32],
            comb_pos: 0,
            comb_delay: 8,
            comb_mix: 0.0,
            autowah: SvfAutoWah::default(),
            pickup_drive: 0.0,
            buzz_amount: 0.0,
            buzz_bp: Biquad::bandpass_peak(fs, 4200.0, 2.0),
            env_track: 0.0,
            wear_noise_gain: 0.0,
            rng: Rng::new(seed),
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.released = false;
        self.sustained = false;
        self.pulse_pos = self.pulse_len;
        self.noise_env = 0.0;
        self.rel_env = 0.0;
        self.env_track = 0.0;
        self.cavity.clear();
        self.comb_buf.fill(0.0);
        self.autowah.clear();
        for m in &mut self.modes {
            m.active = false;
            m.re = 0.0;
            m.im = 0.0;
        }
    }

    fn energy(&self) -> f64 {
        let mut e = self.rel_env * self.rel_env + self.noise_env * self.noise_env;
        for m in &self.modes[..self.mode_count] {
            if m.active {
                e += m.re * m.re + m.im * m.im;
            }
        }
        e += self.cavity.re * self.cavity.re + self.cavity.im * self.cavity.im;
        e
    }
}

/// Pure-Rust Historical/Funk Keys & Orchestral Mallets Synthesizer.
pub struct HistoricKeySynth {
    kind: HistoricKeyKind,
    fs: f64,
    params: HistoricKeyParams,
    voices: Vec<Voice>,
    note_counter: u64,

    // Global performance state
    a4_hz: f64,
    micro_cents: [f64; 12],
    pitch_bend_semi: f64,
    bend_range: f64,
    channel_press: f64,
    sustain_pedal: bool,
    soft_pedal: bool,
    wear: Wear,

    // Tremolo LFO
    trem_phase: f64,

    // Tone / body / pickup stereo biquad bank (4 bands per channel)
    eq_l: [Biquad; 4],
    eq_r: [Biquad; 4],
    lp_l: OnePole,
    lp_r: OnePole,
    dc_l: DcBlocker,
    dc_r: DcBlocker,
    reverb: StageAmbience,
    ctrl_countdown: usize,
    eq_dirty: bool,
}

impl HistoricKeySynth {
    pub fn new(kind: HistoricKeyKind, sample_rate: f64, seed: u64) -> Self {
        let fs = sample_rate.max(8_000.0);
        let params = HistoricKeyParams::defaults_for(kind);
        let mut voices = Vec::with_capacity(MAX_VOICES);
        for i in 0..MAX_VOICES {
            voices.push(Voice::new(fs, seed.wrapping_add(0x9E37_79B9 * (i as u64 + 1))));
        }

        let mut reverb = StageAmbience::new(fs);
        reverb.amount = params.room;
        reverb.room_size = 0.35 + params.room_size * 1.05;
        reverb.damping = 0.45;
        reverb.update();

        let mut synth = Self {
            kind,
            fs,
            params,
            voices,
            note_counter: 0,
            a4_hz: 440.0,
            micro_cents: [0.0; 12],
            pitch_bend_semi: 0.0,
            bend_range: 2.0,
            channel_press: 0.0,
            sustain_pedal: false,
            soft_pedal: false,
            wear: Wear::default(),
            trem_phase: 0.0,
            eq_l: [Biquad::peaking(fs, 1000.0, 1.0, 0.0); 4],
            eq_r: [Biquad::peaking(fs, 1000.0, 1.0, 0.0); 4],
            lp_l: OnePole::new(),
            lp_r: OnePole::new(),
            dc_l: DcBlocker::new(fs, 12.0),
            dc_r: DcBlocker::new(fs, 12.0),
            reverb,
            ctrl_countdown: 0,
            eq_dirty: true,
        };
        synth.rebuild_body_eq();
        synth
    }

    pub fn kind(&self) -> HistoricKeyKind {
        self.kind
    }

    pub fn set_kind(&mut self, kind: HistoricKeyKind) {
        self.kind = kind;
        self.params = HistoricKeyParams::defaults_for(kind);
        self.panic();
        self.eq_dirty = true;
        self.rebuild_body_eq();
    }

    pub fn params(&self) -> &HistoricKeyParams {
        &self.params
    }

    pub fn params_mut(&mut self) -> &mut HistoricKeyParams {
        self.eq_dirty = true;
        &mut self.params
    }

    #[inline]
    fn note_hz(&self, note: u8) -> f64 {
        let pc = (note % 12) as usize;
        let semi = (note as f64 - 69.0) + self.micro_cents[pc] / 100.0;
        self.a4_hz * (semi / 12.0).exp2()
    }

    fn rebuild_body_eq(&mut self) {
        let fs = self.fs;
        let br = self.params.brightness.clamp(0.0, 1.0);
        let res = self.params.resonator.clamp(0.0, 1.0);
        let damp = self.params.damping.clamp(0.0, 1.0);
        let soft_cut = if self.soft_pedal { -3.0 } else { 0.0 };

        // Calibrated 4-band stereo body/pickup/resonator EQ per instrument
        let (specs, lp_hz): ([Biquad; 4], f64) = match self.kind {
            HistoricKeyKind::PianetT => {
                // Calibrated to Pianoteq Pianet T (Orion):
                // Velvety warm singing steel reed over passive electromagnetic pickup bell (~620 Hz),
                // natural passive pickup low-end slope + silky top rolloff (zero drum thump, zero metallic ping)
                let b0 = Biquad::highpass(fs, 135.0, 0.707);
                let b1 = Biquad::peaking(fs, 620.0, 0.72, 5.5 + 2.0 * res);
                let b2 = Biquad::peaking(fs, 2100.0, 0.85, 1.5 + 2.0 * br);
                let b3 = Biquad::lowpass(fs, 2200.0 + 1800.0 * br, 0.72);
                ([b0, b1, b2, b3], 3200.0 + 2600.0 * br)
            }
            HistoricKeyKind::Harpsichord => {
                // Calibrated to VCSL French Harpsichord:
                // Warm spruce soundboard (~145 Hz), crisp quill presence (~2.6 kHz) & brilliance/air
                let lute_tilt = -5.5 * damp;
                let b0 = Biquad::highpass(fs, 55.0, 0.707);
                let b1 = Biquad::peaking(fs, 145.0, 0.90, 6.0 + 2.5 * res);
                let b2 = Biquad::peaking(fs, 2600.0, 1.05, 3.8 + 3.0 * br + lute_tilt);
                let b3 = Biquad::high_shelf(fs, 4800.0, 0.707, 5.0 + 4.5 * br + lute_tilt + soft_cut);
                ([b0, b1, b2, b3], 12500.0 + 7500.0 * br)
            }
            HistoricKeyKind::Clavinet => {
                // Calibrated to Pianoteq Clavinet D6 Auto-Wah:
                // Supports the per-voice SVF Auto-Wah sweep (450-2400 Hz) with tight low-mid,
                // singing resonant mid quack, and balanced funky upper-mid bite
                let b0 = Biquad::highpass(fs, 65.0, 0.707);
                let b1 = Biquad::peaking(fs, 310.0, 0.85, -3.2 + 1.2 * res);
                let b2 = Biquad::peaking(fs, 1020.0, 0.85, 3.2 + 2.0 * br + soft_cut);
                let b3 = Biquad::lowpass(fs, 2150.0 + 2100.0 * br - 600.0 * damp, 0.82);
                ([b0, b1, b2, b3], 3100.0 + 3200.0 * br)
            }
            HistoricKeyKind::Timpani => {
                // Calibrated to VCSL Orchestral Copper Timpani:
                // Tight sub HPF (~82 Hz), warm kettle bloom (~310 Hz & ~850 Hz), smooth felt top rolloff
                let b0 = Biquad::highpass(fs, 82.0, 0.707);
                let b1 = Biquad::peaking(fs, 310.0, 0.90, 7.5 + 2.5 * res);
                let b2 = Biquad::peaking(fs, 850.0, 0.95, 7.0 + 2.0 * res);
                let b3 = Biquad::lowpass(fs, 1800.0 + 2400.0 * br, 0.707);
                ([b0, b1, b2, b3], 2400.0 + 3400.0 * br)
            }
            HistoricKeyKind::Xylophone => {
                // Calibrated to VCSL Concert Rosewood Xylophone:
                // Clean HPF removing low-mid mud, focused rosewood fundamental, crisp 4.5-6.5kHz mallet crack
                let b0 = Biquad::highpass(fs, 440.0, 0.707);
                let b1 = Biquad::peaking(fs, 1100.0, 0.70, -6.5);
                let b2 = Biquad::peaking(fs, 4950.0, 0.88, 9.0 + 3.0 * br + soft_cut);
                let b3 = Biquad::high_shelf(fs, 7500.0, 0.707, 4.0 + 3.0 * br);
                ([b0, b1, b2, b3], 14500.0 + 5000.0 * br)
            }
            HistoricKeyKind::Glockenspiel => {
                // Calibrated to VCSL Orchestral Glockenspiel:
                // Crystalline high steel bar brilliance (2 kHz - 14 kHz)
                let b0 = Biquad::highpass(fs, 460.0, 0.707);
                let b1 = Biquad::peaking(fs, 2200.0, 1.15, 1.5 + 1.5 * res);
                let b2 = Biquad::peaking(fs, 5600.0, 1.15, 4.5 + 3.0 * br + soft_cut);
                let b3 = Biquad::high_shelf(fs, 8000.0, 0.707, 6.5 + 4.0 * br);
                ([b0, b1, b2, b3], 15500.0 + 4500.0 * br)
            }
            HistoricKeyKind::Kalimba => {
                // Calibrated to VCSL Kenyan Kalimba / Mbira:
                // Warm hollow wooden box/gourd (~280 Hz), balanced UpMid tine bite, controlled Air
                let b0 = Biquad::highpass(fs, 18.0, 0.707);
                let b1 = Biquad::peaking(fs, 280.0, 0.85, 1.0 + 1.0 * res);
                let b2 = Biquad::peaking(fs, 2700.0, 0.75, 4.5 + 1.5 * br);
                let b3 = Biquad::high_shelf(fs, 7400.0, 0.707, -5.0 + 2.0 * br + soft_cut);
                ([b0, b1, b2, b3], 12500.0 + 5000.0 * br)
            }
            HistoricKeyKind::Handpan => {
                // Calibrated to FreePats Hang D minor:
                // Focused warm nitrided steel dome (240 - 1250 Hz), subtle gu chamber, ultra-smooth top
                let b0 = Biquad::highpass(fs, 185.0, 0.707);
                let b1 = Biquad::peaking(fs, 560.0, 0.90, 6.5 + 2.0 * res);
                let b2 = Biquad::peaking(fs, 1050.0, 0.95, 9.5 + 2.5 * res);
                let b3 = Biquad::lowpass(fs, 2000.0 + 2400.0 * br, 0.72);
                ([b0, b1, b2, b3], 2800.0 + 4000.0 * br)
            }
        };

        for k in 0..4 {
            self.eq_l[k].set_coeffs_from(specs[k]);
            self.eq_r[k].set_coeffs_from(specs[k]);
        }
        self.lp_l.set_cutoff(fs, lp_hz.min(fs * 0.45));
        self.lp_r.set_cutoff(fs, lp_hz.min(fs * 0.45));

        self.reverb.amount = self.params.room.clamp(0.0, 1.0);
        self.reverb.room_size = 0.35 + self.params.room_size.clamp(0.0, 1.0) * 1.05;
        self.reverb.damping = match self.kind {
            HistoricKeyKind::Timpani | HistoricKeyKind::Handpan | HistoricKeyKind::PianetT => 0.58,
            HistoricKeyKind::Glockenspiel | HistoricKeyKind::Xylophone => 0.32,
            _ => 0.45,
        };
        self.reverb.update();
        self.eq_dirty = false;
    }

    fn alloc_voice(&mut self, note: u8) -> usize {
        // Re-use same note if already active (percussive/key retrigger)
        for (i, v) in self.voices.iter().enumerate() {
            if v.active && v.note == note {
                return i;
            }
        }
        // First inactive voice
        for (i, v) in self.voices.iter().enumerate() {
            if !v.active {
                return i;
            }
        }
        // Voice stealing: pick quietest/oldest voice
        let mut best = 0;
        let mut best_score = f64::MAX;
        for (i, v) in self.voices.iter().enumerate() {
            let score = v.energy() * (if v.released { 0.25 } else { 1.0 });
            if score < best_score {
                best_score = score;
                best = i;
            }
        }
        best
    }

    fn trigger_voice(&mut self, vi: usize, note: u8, velocity: u8) {
        self.note_counter += 1;
        let age = self.note_counter;
        let fs = self.fs;
        let vel_raw = (velocity as f64 / 127.0).clamp(0.01, 1.0);
        let vel = if self.soft_pedal { vel_raw * 0.72 } else { vel_raw };

        // Wear factors (strictly zero / identity when mint)
        let is_mint = self.wear.is_mint();
        let w_tune = if is_mint { 0.0 } else { self.wear.level(WearDomain::Tuning) };
        let w_exc = if is_mint { 0.0 } else { self.wear.level(WearDomain::Exciter) };
        let w_loss = if is_mint { 0.0 } else { self.wear.level(WearDomain::Loss) };
        let w_noise = if is_mint { 0.0 } else { self.wear.level(WearDomain::Noise) };
        let w_struct = if is_mint { 0.0 } else { self.wear.level(WearDomain::Structure) };

        let note_u32 = note as u32;
        let pitch_drift_cents = if is_mint {
            0.0
        } else {
            self.wear.part_gauss(note_u32, 11) * 14.0 * w_tune
        };
        let exc_wear = if is_mint {
            0.0
        } else {
            self.wear.part(note_u32, 23) * 0.35 * w_exc
        };
        let loss_mul = if is_mint {
            1.0
        } else {
            let dead = self.wear.fault(note_u32, 37, WearDomain::Loss, 0.15);
            (1.0 - 0.45 * w_loss - 0.45 * dead).clamp(0.18, 1.0)
        };
        let struct_detune = if is_mint {
            0.0
        } else {
            self.wear.part_gauss(note_u32, 53) * 0.018 * w_struct
        };

        let mut f0 = self.note_hz(note) * (pitch_drift_cents / 1200.0).exp2();
        // Keep Timpani in realistic orchestral range if triggered very high, while staying pitch-accurate
        let base_f0 = f0;
        let pitch_bend_mul = (self.pitch_bend_semi / 12.0).exp2();
        f0 *= pitch_bend_mul;

        let hardness = (self.params.hardness + exc_wear).clamp(0.02, 1.0);
        let brightness = self.params.brightness.clamp(0.0, 1.0);
        let coupler = self.params.coupler_4ft.clamp(0.0, 1.0);
        let damping = self.params.damping.clamp(0.0, 1.0);
        let buzz = self.params.buzz_tine.clamp(0.0, 1.0);
        let resonator = self.params.resonator.clamp(0.0, 1.0);

        // Natural stereo keyboard / bar panning across range
        let pan = ((note as f64 - 60.0) / 36.0).clamp(-0.68, 0.68);
        let pan_ang = (pan + 1.0) * 0.25 * PI;

        let v = &mut self.voices[vi];
        v.reset();
        v.active = true;
        v.note = note;
        v.age = age;
        v.vel = vel;
        v.base_f0 = base_f0;
        v.cur_f0 = f0;
        v.target_f0 = f0;
        v.pan_l = pan_ang.cos();
        v.pan_r = pan_ang.sin();
        v.pitch_snap_cents = 0.0;
        v.pitch_snap_decay = (-1.0 / (0.012 * fs)).exp();
        v.cavity_mix = 0.0;
        v.direct_noise_mix = 0.0;
        v.comb_mix = 0.0;
        v.pickup_drive = 0.0;
        v.buzz_amount = 0.0;
        v.rel_amp = 0.0;
        v.wear_noise_gain = if is_mint { 0.0 } else { 0.045 * w_noise };

        // Pitch-register decay scaling (higher notes naturally decay faster)
        let reg_scale = (261.63 / base_f0.clamp(45.0, 4200.0)).powf(0.42).clamp(0.28, 2.2);

        match self.kind {
            HistoricKeyKind::PianetT => {
                // Hohner Pianet T (Orion) — silicone sticky-pad plucked steel reeds:
                // Singing warm steel-reed fundamental + 2nd/3rd harmonics through passive pickup coil,
                // with only a subtle, authentic sticky-pad release click (-20 to -24 dB below tonal reed).
                let contact_ms = (0.88 - 0.34 * hardness - 0.16 * vel).clamp(0.24, 1.05);
                v.pulse_len = ((contact_ms * 0.001 * fs) as usize).max(4);
                v.pulse_pos = 0;
                v.pulse_amp = 0.24 * vel.powf(1.28);
                // Subtle sticky-pad detachment click (~10 ms), strictly -20..-24 dB below singing reed
                v.noise_amp = (0.022 + 0.016 * hardness) * vel;
                v.noise_env = 1.0;
                v.noise_decay = (-1.0 / (0.010 * fs)).exp();
                v.noise_bp = Biquad::bandpass_peak(fs, 900.0 + 600.0 * brightness, 0.95);
                v.direct_noise_mix = 0.24;
                v.stage_decay = (-1.0 / (0.28 * fs)).exp();
                v.pickup_drive = 0.10 + 0.18 * vel + 0.08 * brightness;

                // Tiny authentic silicone-pad release pitch settle (-3..-5.5 cents over 7 ms, rock-solid pitch)
                v.pitch_snap_cents = -(3.0 + 2.5 * vel);
                v.pitch_snap_decay = (-1.0 / (0.007 * fs)).exp();

                // No low-frequency drum cavity — passive pickup body warmth is shaped cleanly in EQ
                v.cavity_mix = 0.0;

                v.rel_amp = 0.006 * vel;
                v.rel_bp = Biquad::bandpass_peak(fs, 480.0, 1.2);
                v.rel_decay = (-1.0 / (0.014 * fs)).exp();

                // Pure warm steel-reed harmonic series (H1..H9) shaped by Hz-based passive pickup coil rolloff
                let ratios = [1.0, 2.0, 3.001, 4.003, 5.006, 6.012, 7.022, 8.035, 9.050];
                let weights = [0.72, 1.00, 0.88, 0.56, 0.42, 0.28, 0.16, 0.10, 0.06];
                let coil_hz = (1120.0 + 580.0 * brightness + 260.0 * vel)
                    * (261.63 / f0.clamp(110.0, 700.0)).powf(0.24);
                let mut count = 0;
                for k in 0..ratios.len() {
                    let kf = k as f64;
                    let mode_hz = f0 * ratios[k];
                    let vel_tilt = if k == 0 {
                        1.08 - 0.16 * vel
                    } else {
                        (0.55 + 0.65 * vel).powf(0.42 * kf.min(3.0))
                    };
                    // Physical passive electromagnetic pickup coil rolloff by absolute frequency (Hz)
                    let coil_roll = (-(mode_hz / coil_hz).powf(1.55)).exp();
                    // On C5+ upper register, fundamental sings cleanly while upper partials soften naturally
                    let hi_fund = if k == 0 && f0 > 380.0 {
                        1.0 + 0.85 * ((f0 - 380.0) / 300.0).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    let g = weights[k] * coil_roll * vel_tilt * hi_fund;
                    let t_slow = (5.0 * reg_scale / (1.0 + 0.18 * kf)) * (1.0 - 0.50 * damping) * loss_mul;
                    let t_fast = (t_slow * 0.65).max(0.18);
                    let t_rel = (0.14 + 0.08 * (1.0 - damping)).max(0.05);
                    let ratio = ratios[k] * (1.0 + struct_detune * kf * 0.12);
                    v.modes[count].configure(fs, f0, ratio, t_fast, t_slow, t_rel, g * 0.34, 0.0, 0.0);
                    count += 1;
                }
                v.mode_count = count;
            }

            HistoricKeyKind::Harpsichord => {
                // French Double-Manual Harpsichord:
                // Quill-plucked 8' choir + optional 4' octave coupler + lute stop + jack-return thump!
                // Harpsichord dynamics are naturally compressed (quill plucks at near-constant force)
                let h_vel = 0.62 + 0.38 * vel;
                let contact_ms = (0.42 - 0.22 * hardness).clamp(0.12, 0.65);
                v.pulse_len = ((contact_ms * 0.001 * fs) as usize).max(3);
                v.pulse_pos = 0;
                v.pulse_amp = 0.32 * h_vel;
                v.noise_amp = (0.12 + 0.12 * hardness) * h_vel;
                v.noise_env = 1.0;
                v.noise_decay = (-1.0 / (0.006 * fs)).exp();
                v.noise_bp = Biquad::bandpass_peak(fs, 4400.0 + 2200.0 * brightness, 1.2);
                v.stage_decay = (-1.0 / (0.32 * fs)).exp();

                // Mechanical jack-return release thump (wood + felt damper landing on string)
                v.rel_amp = (0.06 + 0.16 * buzz) * h_vel;
                v.rel_bp = Biquad::bandpass_peak(fs, 520.0 + 380.0 * brightness, 1.8);
                v.rel_decay = (-1.0 / (0.022 * fs)).exp();

                // Pluck position beta (lute/buff stop shifts effective pluck nearer bridge & damps highs)
                let beta = 0.14 - 0.07 * damping;
                let inharm_b = 4.2e-5;
                let mut count = 0;

                // 8' choir: 10 harmonics
                for k in 1..=10usize {
                    let kf = k as f64;
                    let ratio = kf * (1.0 + inharm_b * kf * kf).sqrt() * (1.0 + struct_detune * 0.12 * kf);
                    let pluck_comb = (PI * kf * beta).sin().abs().max(0.18);
                    let slope = 1.0 / kf.powf(0.62 - 0.22 * brightness + 0.45 * damping);
                    let g = pluck_comb * slope * 0.38;
                    let t_slow = (5.2 * reg_scale / (1.0 + 0.32 * kf)) * (1.0 - 0.65 * damping) * loss_mul;
                    let t_fast = (t_slow * 0.38).max(0.14);
                    let t_rel = 0.048;
                    v.modes[count].configure(fs, f0, ratio, t_fast, t_slow, t_rel, g, 0.0, 0.0);
                    count += 1;
                }

                // 4' octave coupler choir (6 harmonics, slightly detuned +3.2 cents for French shimmer)
                if coupler > 0.01 {
                    let detune_4ft = (3.2_f64 / 1200.0).exp2();
                    for k in 1..=6usize {
                        if count >= MAX_MODES {
                            break;
                        }
                        let kf = k as f64;
                        let ratio = 2.0 * detune_4ft * kf * (1.0 + inharm_b * 1.4 * kf * kf).sqrt();
                        let pluck_comb = (PI * kf * (beta * 1.15)).sin().abs().max(0.20);
                        let g = coupler * pluck_comb / kf.powf(0.95) * 0.26;
                        let t_slow = (3.8 * reg_scale / (1.0 + 0.38 * kf)) * (1.0 - 0.60 * damping) * loss_mul;
                        let t_fast = (t_slow * 0.35).max(0.10);
                        v.modes[count].configure(fs, f0, ratio, t_fast, t_slow, 0.042, g, 0.0, 0.0);
                        count += 1;
                    }
                }
                v.mode_count = count;
            }

            HistoricKeyKind::Clavinet => {
                // Funk Clavinet D6 + Envelope-Following Resonant Auto-Wah SVF:
                // Rubber-tangent strike + pitch snap + dual magnetic pickup + genuine SVF Auto-Wah!
                let contact_ms = (0.48 - 0.24 * hardness - 0.10 * vel).clamp(0.14, 0.65);
                v.pulse_len = ((contact_ms * 0.001 * fs) as usize).max(3);
                v.pulse_pos = 0;
                v.pulse_amp = 0.26 * vel.powf(1.10);
                v.noise_amp = (0.045 + 0.06 * hardness + 0.03 * buzz) * vel;
                v.noise_env = 1.0;
                v.noise_decay = (-1.0 / (0.005 * fs)).exp();
                v.noise_bp = Biquad::bandpass_peak(fs, 2200.0 + 1600.0 * brightness, 1.3);
                v.stage_decay = (-1.0 / (0.20 * fs)).exp();

                // Velocity-driven rubber-tangent pitch snap (+5..+20 cents decaying in 14 ms)
                v.pitch_snap_cents = (5.0 + 15.0 * vel * vel) * (0.6 + 0.5 * hardness);
                v.pitch_snap_decay = (-1.0 / (0.014 * fs)).exp();

                // Dual magnetic pickup comb-filter + warm flux drive
                v.comb_delay = (2.0 + (1.0 - brightness) * 5.0) as usize;
                v.comb_mix = 0.14 + 0.24 * coupler;
                v.pickup_drive = 0.35 + 0.55 * vel + 0.20 * brightness;

                // Genuine envelope-following Auto-Wah resonant SVF (420 Hz -> 2400 Hz, Q ~ 3.2-5.5)
                let wah_min = 420.0 + 110.0 * brightness;
                let wah_max = (1050.0 + 1150.0 * brightness) * (0.72 + 0.38 * hardness) * (0.85 + 0.25 * vel);
                let wah_q = 3.2 + 1.6 * resonator + 0.45 * vel;
                let wah_peak = (0.42 + 0.58 * vel).clamp(0.32, 1.0);
                let wah_lfo_hz = 1.4 + 3.0 * self.params.tremolo_rate;
                let wah_lfo_depth = (self.params.tremolo * 0.85).clamp(0.0, 0.58);
                v.autowah.trigger(
                    fs,
                    wah_min,
                    wah_max,
                    wah_q,
                    8.0 - 4.0 * hardness,
                    220.0 + 150.0 * (1.0 - damping),
                    wah_peak,
                    wah_lfo_hz,
                    wah_lfo_depth,
                );

                // Staccato yarn-damper release click
                v.rel_amp = (0.04 + 0.10 * buzz) * vel;
                v.rel_bp = Biquad::bandpass_peak(fs, 1150.0, 1.5);
                v.rel_decay = (-1.0 / (0.014 * fs)).exp();

                let inharm_b = 4.5e-5;
                let mut count = 0;
                for k in 1..=14usize {
                    let kf = k as f64;
                    let ratio = kf * (1.0 + inharm_b * kf * kf).sqrt() * (1.0 + struct_detune * 0.12 * kf);
                    // Funk Clavinet string spectrum: rich H2..H6 for the Auto-Wah to sculpt
                    let pickup_pos = 0.13 + 0.08 * brightness;
                    let comb = (PI * kf * pickup_pos).sin().abs().max(0.36);
                    let slope = 1.0 / kf.powf(0.62 - 0.18 * brightness - 0.08 * vel + 0.30 * damping);
                    let g = comb * slope * 0.28;
                    let t_slow = (2.45 * reg_scale / (1.0 + 0.20 * kf)) * (1.0 - 0.50 * damping) * loss_mul;
                    let t_fast = (t_slow * 0.55).max(0.14);
                    let t_rel = 0.036;
                    v.modes[count].configure(fs, f0, ratio, t_fast, t_slow, t_rel, g, 0.0, 0.0);
                    count += 1;
                }
                v.mode_count = count;
            }

            HistoricKeyKind::Timpani => {
                // Orchestral Copper Timpani:
                // Kettle-coupled circular membrane modes (preferred pitch = (1,1) = 1.00)
                // plus copper kettle air-cavity resonance & pedal glissando!
                let contact_ms = (8.5 - 4.8 * hardness - 2.2 * vel).clamp(1.8, 10.0);
                v.pulse_len = ((contact_ms * 0.001 * fs) as usize).max(8);
                v.pulse_pos = 0;
                v.pulse_amp = 0.56 * vel.powf(1.20);
                v.noise_amp = (0.02 + 0.04 * hardness) * vel;
                v.noise_env = 1.0;
                v.noise_decay = (-1.0 / (0.014 * fs)).exp();
                v.noise_bp = Biquad::bandpass_peak(fs, 380.0 + 620.0 * vel * hardness, 1.1);
                v.stage_decay = (-1.0 / (0.28 * fs)).exp();

                // Slight skin tension-stretch pitch drop on fortissimo strikes
                v.pitch_snap_cents = 14.0 * vel * vel;
                v.pitch_snap_decay = (-1.0 / (0.035 * fs)).exp();

                // Copper kettle cavity resonance (supports fundamental & warmth)
                v.cavity.configure(fs, f0 * 0.98, 0.55 * loss_mul, 0.32 * resonator);
                v.cavity_mix = 0.45 * resonator;

                // Measured VCSL Timpani & Rossing kettle-drum harmonic series:
                // (1,1)=1.00, (2,1)=1.50, (3,1)=1.98, (4,1)=2.44, (5,1)=2.91,
                // plus damped (0,1)=0.84, (0,2)=1.27, (1,2)=2.28, (6,1)=3.36
                let modes_spec: [(f64, f64, f64); 9] = [
                    (0.84, 0.24, 0.42), // (0,1) fast-damped kettle-air mode
                    (1.00, 1.00, 1.00), // (1,1) principal pitch mode
                    (1.27, 0.28, 0.52), // (0,2) center thump mode
                    (1.50, 0.72, 0.84), // (2,1) musical fifth
                    (1.98, 0.44, 0.68), // (3,1) octave
                    (2.28, 0.24, 0.46), // (1,2)
                    (2.44, 0.36, 0.54), // (4,1) major tenth
                    (2.91, 0.22, 0.42), // (5,1) twelfth
                    (3.36, 0.12, 0.32), // (6,1)
                ];
                let mut count = 0;
                for (k, &(ratio, amp, decay_w)) in modes_spec.iter().enumerate() {
                    let hf = (-(k as f64) * (0.26 - 0.16 * brightness - 0.10 * vel)).exp();
                    let g = amp * hf * 0.48;
                    let t_slow = (3.4 * reg_scale * decay_w) * (1.0 - 0.65 * damping) * loss_mul;
                    let t_fast = (t_slow * 0.42).max(0.14);
                    let t_rel = (t_slow * 0.75).max(0.25); // timpani rings freely unless damped
                    let r_adj = ratio * (1.0 + struct_detune * 0.25 * (k as f64) * 0.2);
                    v.modes[count].configure(fs, f0, r_adj, t_fast, t_slow, t_rel, g, 0.0, 0.0);
                    count += 1;
                }
                v.mode_count = count;
            }

            HistoricKeyKind::Xylophone => {
                // Concert Rosewood Xylophone (hard mallet, 1 : 3.0 : 6.0 bright woody crack):
                // ~1.5 ms crisp mallet impact + short, punchy rosewood bar decay!
                let contact_ms = (0.28 - 0.12 * hardness - 0.06 * vel).clamp(0.09, 0.38);
                v.pulse_len = ((contact_ms * 0.001 * fs) as usize).max(2);
                v.pulse_pos = 0;
                v.pulse_amp = 0.24 * vel.powf(1.15);
                // Signature crisp ~2.5 ms hard rosewood mallet crack radiating directly
                v.noise_amp = (0.34 + 0.28 * hardness) * vel;
                v.noise_env = 1.0;
                v.noise_decay = (-1.0 / (0.0026 * fs)).exp();
                v.noise_bp = Biquad::bandpass_peak(fs, 4700.0 + 1600.0 * brightness, 0.65);
                v.direct_noise_mix = 1.45;
                v.stage_decay = (-1.0 / (0.065 * fs)).exp();

                // Tuned resonator tube underneath bar (short, clean fundamental support)
                v.cavity.configure(fs, f0, 0.14 * loss_mul, 0.12 * resonator);
                v.cavity_mix = 0.14 * resonator;

                // Steep orchestral register decay: C4 ~1.3s, C5 ~0.90s, C6 ~0.50s
                let xylo_reg = (1046.5 / base_f0.clamp(250.0, 4200.0)).powf(0.66).clamp(0.32, 2.2);
                // Arch-cut rosewood bars: C4/G4 ~3.00:6.10, C5/C6 less deeply undercut -> ~2.78-2.92:5.62
                let hi_t = ((base_f0 - 740.0) / 360.0).clamp(0.0, 1.0);
                let vhi_t = ((base_f0 - 1200.0) / 900.0).clamp(0.0, 1.0);
                let r2 = 3.004 - 0.06 * hi_t - 0.18 * vhi_t;
                let r3 = 6.180 - 0.56 * hi_t;

                // Arch-cut rosewood bar modes: 1.00 : 3.00 (twelfth) : ~5.62-6.18 (crisp woody crack)
                let modes_spec: [(f64, f64, f64); 6] = [
                    (1.000, 1.00, 1.00),                  // principal rosewood bar fundamental
                    (r2,    0.34 + 0.65 * vhi_t, 0.30 + 0.14 * vhi_t), // classic xylophone twelfth (brighter on C6)
                    (r3,    0.46, 0.30),                  // 3rd bar overtone (Pres 4-6 kHz on C5/G4)
                    (4.250, 0.10, 0.14),                  // mallet edge knock
                    (8.800, 0.14, 0.12),                  // high rosewood air crack
                    (12.80, 0.56, 0.16),                  // high C4/G4 mallet-bar air crack
                ];
                let mut count = 0;
                for (k, &(ratio, amp, decay_w)) in modes_spec.iter().enumerate() {
                    let hf = (-(k as f64) * (0.10 - 0.06 * brightness)).exp();
                    let g = amp * hf * 0.32;
                    let t_slow = (0.98 * xylo_reg * decay_w) * (1.0 - 0.45 * damping) * loss_mul;
                    let t_fast = (t_slow * 0.42).max(0.045);
                    v.modes[count].configure(
                        fs,
                        f0,
                        ratio * (1.0 + struct_detune * 0.15),
                        t_fast,
                        t_slow,
                        t_slow,
                        g,
                        0.0,
                        0.0,
                    );
                    count += 1;
                }
                v.mode_count = count;
            }

            HistoricKeyKind::Glockenspiel => {
                // Orchestral Steel Glockenspiel:
                // Non-undercut steel bar modes (1 : 2.76 : 5.40 : 8.93) + crystalline metallic ping!
                let contact_ms = (0.55 - 0.32 * hardness - 0.14 * vel).clamp(0.12, 0.75);
                v.pulse_len = ((contact_ms * 0.001 * fs) as usize).max(2);
                v.pulse_pos = 0;
                v.pulse_amp = 0.46 * vel.powf(1.15);
                v.noise_amp = (0.12 + 0.16 * hardness) * vel;
                v.noise_env = 1.0;
                v.noise_decay = (-1.0 / (0.0028 * fs)).exp();
                v.noise_bp = Biquad::bandpass_peak(fs, 6800.0 + 2800.0 * brightness, 1.5);
                v.stage_decay = (-1.0 / (0.16 * fs)).exp();

                // Measured VCSL Glockenspiel steel bar ratios
                let modes_spec: [(f64, f64, f64); 7] = [
                    (1.000, 1.00, 1.00),
                    (2.765, 0.58, 0.66),
                    (5.404, 0.38, 0.42),
                    (8.933, 0.22, 0.26),
                    (1.004, 0.14, 0.85), // subtle bar-mount beating shimmer
                    (3.520, 0.08, 0.22), // torsional steel mode
                    (7.610, 0.14, 0.22),
                ];
                let mut count = 0;
                for (k, &(ratio, amp, decay_w)) in modes_spec.iter().enumerate() {
                    let hf = (-(k as f64) * (0.18 - 0.12 * brightness)).exp();
                    let g = amp * hf * 0.50;
                    let t_slow = (3.6 * reg_scale * decay_w) * (1.0 - 0.65 * damping) * loss_mul;
                    let t_fast = (t_slow * 0.55).max(0.14);
                    let t_rel = if self.sustain_pedal { t_slow } else { t_slow * 0.88 };
                    v.modes[count].configure(
                        fs,
                        f0,
                        ratio * (1.0 + struct_detune * 0.10),
                        t_fast,
                        t_slow,
                        t_rel,
                        g,
                        0.0,
                        0.0,
                    );
                    count += 1;
                }
                v.mode_count = count;
            }

            HistoricKeyKind::Kalimba => {
                // African Kalimba / Mbira:
                // Clamped-free steel tines (1.0 : 6.27 cantilever bar!) + warm hollow wooden box
                // thump & sympathetic neighbor tines + subtle high-Air mirliton buzz!
                let contact_ms = (1.35 - 0.65 * hardness - 0.28 * vel).clamp(0.32, 1.8);
                v.pulse_len = ((contact_ms * 0.001 * fs) as usize).max(4);
                v.pulse_pos = 0;
                v.pulse_amp = 0.22 * vel.powf(1.12);
                // Direct crisp thumb-nail pluck click (1.8-3.8 kHz) for realistic attack spectrum
                v.noise_amp = (0.045 + 0.045 * hardness) * vel;
                v.noise_env = 1.0;
                v.noise_decay = (-1.0 / (0.0045 * fs)).exp();
                v.noise_bp = Biquad::bandpass_peak(fs, 2600.0 + 1200.0 * brightness, 0.85);
                v.direct_noise_mix = 0.55;
                v.stage_decay = (-1.0 / (0.14 * fs)).exp();

                // Warm hollow wooden gourd / box Helmholtz resonator (~310-390 Hz)
                let gourd_hz = 310.0 + 75.0 * (f0 / 700.0).clamp(0.0, 1.0);
                let cav_scale = (420.0 / base_f0.clamp(220.0, 1000.0)).powf(0.45).clamp(0.45, 1.15);
                v.cavity.configure(fs, gourd_hz, 0.30 * loss_mul, 0.20 * resonator * cav_scale);
                v.cavity_mix = 0.22 * resonator * cav_scale;

                // Subtle authentic mirliton / bottle-cap buzz in the Air band (7.5-10.5 kHz)
                v.buzz_amount = buzz * (0.09 + 0.12 * vel);
                v.buzz_bp = Biquad::bandpass_peak(fs, 8200.0 + 2200.0 * brightness, 1.6);

                // Gentler register scaling so higher tines still sustain warmly (~2.0-2.5s)
                let kal_reg = (350.0 / base_f0.clamp(120.0, 2000.0)).powf(0.22).clamp(0.55, 1.5);

                // Fixed wooden box Sub-thump (~42 Hz), Bass knock (~145 Hz),
                // and shared soundboard/bridge sympathetic resonances (~435 Hz LoMid & ~615 Hz Mid)
                let sub_ratio = 42.0 / f0;
                let bass_ratio = 145.0 / f0;
                let board_lo_ratio = 435.0 / f0;
                let board_mid_ratio = 615.0 / f0;
                let sub_amp = if f0 < 400.0 { 0.26 } else { 0.18 };
                let bass_amp = if f0 < 400.0 { 0.045 } else { 0.18 };

                // Measured VCSL Mbira: clamped-free steel tine (1.00, 6.27, 11.40)
                // + shared wooden soundboard/bridge sympathetic modes + Sub/Bass box thump
                let modes_spec: [(f64, f64, f64); 11] = [
                    (1.000,           0.54,     1.00), // principal steel tine fundamental (rock-solid pitch!)
                    (0.882,           0.14,     0.58), // sympathetic lower neighbor tine
                    (1.138,           0.12,     0.50), // sympathetic upper neighbor tine
                    (2.003,           0.22,     0.44), // gentle tine octave
                    (3.120,           0.22,     0.30), // upper-mid bridge overtone
                    (6.270,           0.50,     0.30), // 2nd clamped-free cantilever steel bar mode!
                    (11.42,           0.09,     0.14), // 3rd cantilever metallic Air zing!
                    (board_lo_ratio,  0.22,     0.54), // shared wooden soundboard LoMid resonance (~435 Hz)
                    (board_mid_ratio, 0.20,     0.50), // shared wooden soundboard Mid resonance (~615 Hz)
                    (sub_ratio,       sub_amp,  0.24), // hollow wooden box Sub thumb-thump (~42 Hz)
                    (bass_ratio,      bass_amp, 0.24), // hollow wooden box Bass knock (~145 Hz)
                ];
                let mut count = 0;
                for (k, &(ratio, amp, decay_w)) in modes_spec.iter().enumerate() {
                    let hf = if k >= 7 {
                        1.0
                    } else {
                        (-(k as f64) * (0.08 - 0.05 * brightness)).exp()
                    };
                    let g = amp * hf * 0.28;
                    let t_slow = (2.45 * kal_reg * decay_w) * (1.0 - 0.50 * damping) * loss_mul;
                    let t_fast = (t_slow * 0.35).max(0.06);
                    v.modes[count].configure(
                        fs,
                        f0,
                        ratio * (1.0 + struct_detune * 0.16),
                        t_fast,
                        t_slow,
                        t_slow * 0.82,
                        g,
                        0.0,
                        0.0,
                    );
                    count += 1;
                }
                v.mode_count = count;
            }

            HistoricKeyKind::Handpan => {
                // Handpan / Hang Drum:
                // Harmonic-tuned nitrided steel dome (1 : 2 : 3) + deep Helmholtz *gu* chamber!
                let contact_ms = (4.6 - 2.4 * hardness - 1.2 * vel).clamp(1.1, 6.2);
                v.pulse_len = ((contact_ms * 0.001 * fs) as usize).max(6);
                v.pulse_pos = 0;
                v.pulse_amp = 0.46 * vel.powf(1.18);
                // Soft finger-slap skin transient
                v.noise_amp = (0.015 + 0.025 * hardness) * vel;
                v.noise_env = 1.0;
                v.noise_decay = (-1.0 / (0.008 * fs)).exp();
                v.noise_bp = Biquad::bandpass_peak(fs, 520.0 + 480.0 * brightness, 1.2);
                v.stage_decay = (-1.0 / (0.26 * fs)).exp();

                // Deep Helmholtz *gu* chamber (~93-110 Hz fixed shell air cavity, ~-30dB below dome)
                let gu_hz = 93.0 + 18.0 * (1.0 - resonator);
                v.cavity.configure(fs, gu_hz, 0.38 * loss_mul, 0.06 * resonator);
                v.cavity_mix = 0.08 * resonator;

                // Measured FreePats Hang D minor: 1.00, 1.985 (octave), 2.965 (compound fifth),
                // plus gentle detuned shimmer doublet & sympathetic neighboring tonefield bleed
                let symp = 0.06 + 0.14 * coupler;
                let modes_spec: [(f64, f64, f64); 8] = [
                    (1.000, 1.00, 1.00),       // tonefield fundamental
                    (1.0035, 0.16, 0.92),      // warm steel shimmer doublet
                    (1.992, 0.68, 0.80),       // tuned octave (2:1)
                    (2.978, 0.38, 0.60),       // tuned compound fifth (3:1)
                    (0.502, symp * 0.35, 0.65),// subtle sympathetic Ding / octave below
                    (1.333, symp * 0.70, 0.58),// sympathetic adjacent tonefield (4th)
                    (1.498, symp * 0.65, 0.60),// sympathetic adjacent tonefield (5th)
                    (4.020, 0.08, 0.30),       // subtle dome overtone
                ];
                let mut count = 0;
                for (k, &(ratio, amp, decay_w)) in modes_spec.iter().enumerate() {
                    let hf = (-(k as f64) * (0.34 - 0.20 * brightness - 0.08 * vel)).exp();
                    let g = amp * hf * 0.46;
                    let t_slow = (3.2 * reg_scale * decay_w) * (1.0 - 0.62 * damping) * loss_mul;
                    let t_fast = (t_slow * 0.55).max(0.18);
                    v.modes[count].configure(
                        fs,
                        f0,
                        ratio * (1.0 + struct_detune * 0.15),
                        t_fast,
                        t_slow,
                        t_slow * 0.92,
                        g,
                        0.0,
                        0.0,
                    );
                    count += 1;
                }
                v.mode_count = count;
            }
        }
    }

    fn update_voice_pitches(&mut self) {
        let fs = self.fs;
        let global_bend = self.pitch_bend_semi;
        // Timpani pedal glissando smooths pitch transitions smoothly in real time
        let gliss_tau = match self.kind {
            HistoricKeyKind::Timpani => 0.015 + 0.28 * self.params.pedal_gliss,
            _ => 0.008 + 0.09 * self.params.pedal_gliss,
        };
        let glide_alpha = 1.0 - (-(CTRL_BLOCK as f64) / (gliss_tau * fs)).exp();

        for v in &mut self.voices {
            if !v.active {
                continue;
            }
            let total_semi = global_bend + v.note_bend_semi;
            let snap_mul = if v.pitch_snap_cents.abs() > 0.02 {
                v.pitch_snap_cents *= v.pitch_snap_decay.powi(CTRL_BLOCK as i32);
                (v.pitch_snap_cents / 1200.0).exp2()
            } else {
                1.0
            };
            v.target_f0 = v.base_f0 * (total_semi / 12.0).exp2() * snap_mul;
            let diff = v.target_f0 - v.cur_f0;
            if diff.abs() > 1e-4 {
                v.cur_f0 += diff * glide_alpha;
                for m in &mut v.modes[..v.mode_count] {
                    if m.active {
                        m.retune(fs, v.cur_f0 * m.ratio);
                    }
                }
            }
        }
    }
}

impl PmsInstrument for HistoricKeySynth {
    fn note_on(&mut self, note: u8, velocity: u8) {
        if velocity == 0 {
            self.note_off(note);
            return;
        }
        let vi = self.alloc_voice(note);
        self.trigger_voice(vi, note, velocity);
    }

    fn note_off(&mut self, note: u8) {
        self.note_off_velocity(note, 64);
    }

    fn note_off_velocity(&mut self, note: u8, velocity: u8) {
        let rel_vel = (velocity as f64 / 127.0).clamp(0.15, 1.0);
        for v in &mut self.voices {
            if v.active && v.note == note && !v.released {
                if self.sustain_pedal {
                    v.sustained = true;
                } else {
                    v.released = true;
                    if v.rel_amp > 1e-5 {
                        v.rel_env = rel_vel;
                    }
                }
            }
        }
    }

    fn control_change(&mut self, cc: u8, value: u8) {
        let norm = (value as f64 / 127.0).clamp(0.0, 1.0);
        match cc {
            64 => {
                let down = value >= 64;
                if self.sustain_pedal && !down {
                    for v in &mut self.voices {
                        if v.active && v.sustained {
                            v.sustained = false;
                            v.released = true;
                            if v.rel_amp > 1e-5 {
                                v.rel_env = 0.65;
                            }
                        }
                    }
                }
                self.sustain_pedal = down;
            }
            67 => {
                self.soft_pedal = value >= 64;
                self.eq_dirty = true;
            }
            120 | 123 => self.panic(),
            _ => {
                for spec in CONTROLS {
                    if spec.cc == Some(cc) {
                        self.set_control(spec.id, norm);
                        return;
                    }
                }
            }
        }
    }

    fn pitch_bend(&mut self, value_14bit: u16) {
        let norm = (value_14bit as f64 - 8192.0) / 8192.0;
        self.pitch_bend_semi = norm.clamp(-1.0, 1.0) * self.bend_range;
    }

    fn set_bend_range(&mut self, semitones: f64) {
        self.bend_range = semitones.clamp(0.0, 24.0);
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
        let s = semitones.clamp(-24.0, 24.0);
        for voice in &mut self.voices {
            if voice.active && voice.note == note {
                voice.note_bend_semi = s;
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
        CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f64) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match id {
            "hardness" => self.params.hardness = v,
            "brightness" => {
                self.params.brightness = v;
                self.eq_dirty = true;
            }
            "coupler_4ft" => self.params.coupler_4ft = v,
            "damping" => {
                self.params.damping = v;
                self.eq_dirty = true;
            }
            "pedal_gliss" => self.params.pedal_gliss = v,
            "buzz_tine" => self.params.buzz_tine = v,
            "tremolo" => self.params.tremolo = v,
            "tremolo_rate" => self.params.tremolo_rate = v,
            "resonator" => {
                self.params.resonator = v;
                self.eq_dirty = true;
            }
            "room" => {
                self.params.room = v;
                self.eq_dirty = true;
            }
            "room_size" => {
                self.params.room_size = v;
                self.eq_dirty = true;
            }
            "volume" => self.params.volume = v,
            _ => return false,
        }
        true
    }

    fn get_control(&self, id: &str) -> Option<f64> {
        Some(match id {
            "hardness" => self.params.hardness,
            "brightness" => self.params.brightness,
            "coupler_4ft" => self.params.coupler_4ft,
            "damping" => self.params.damping,
            "pedal_gliss" => self.params.pedal_gliss,
            "buzz_tine" => self.params.buzz_tine,
            "tremolo" => self.params.tremolo,
            "tremolo_rate" => self.params.tremolo_rate,
            "resonator" => self.params.resonator,
            "room" => self.params.room,
            "room_size" => self.params.room_size,
            "volume" => self.params.volume,
            _ => return None,
        })
    }

    fn set_wear(&mut self, wear: Wear) {
        self.wear = wear;
    }

    fn wear(&self) -> Wear {
        self.wear
    }

    fn set_tuning_hz(&mut self, a4: f64) {
        self.a4_hz = a4.clamp(380.0, 500.0);
    }

    fn set_micro_tuning(&mut self, cents: [f64; 12]) {
        self.micro_cents = cents;
    }

    fn panic(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.sustain_pedal = false;
    }

    fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        if self.eq_dirty {
            self.rebuild_body_eq();
        }

        let trem_hz = 1.5 + 8.5 * self.params.tremolo_rate;
        let trem_inc = TWO_PI * trem_hz / self.fs;
        // On Clavinet, `tremolo` drives the Auto-Wah LFO sweep rather than heavy amplitude tremolo
        let trem_depth = if self.kind == HistoricKeyKind::Clavinet {
            (0.25 * self.channel_press).clamp(0.0, 1.0)
        } else {
            (self.params.tremolo + 0.25 * self.channel_press).clamp(0.0, 1.0)
        };
        // Studio-calibrated per-instrument output trim (-14..-10 dBFS single note, < -1.5 dBFS 4-note chord)
        let kind_gain = match self.kind {
            HistoricKeyKind::PianetT => 0.44,
            HistoricKeyKind::Harpsichord => 0.16,
            HistoricKeyKind::Clavinet => 0.36,
            HistoricKeyKind::Timpani => 0.045,
            HistoricKeyKind::Xylophone => 0.19,
            HistoricKeyKind::Glockenspiel => 0.175,
            HistoricKeyKind::Kalimba => 1.45,
            HistoricKeyKind::Handpan => 0.44,
        };
        let master_gain = self.params.volume * kind_gain;

        for i in 0..n {
            if self.ctrl_countdown == 0 {
                self.ctrl_countdown = CTRL_BLOCK;
                self.update_voice_pitches();
            }
            self.ctrl_countdown -= 1;

            // Optical / vintage stereo tremolo LFO
            self.trem_phase += trem_inc;
            if self.trem_phase >= TWO_PI {
                self.trem_phase -= TWO_PI;
            }
            let trem_l = 1.0 - trem_depth * 0.42 * (0.5 + 0.5 * self.trem_phase.sin());
            let trem_r = 1.0 - trem_depth * 0.42 * (0.5 + 0.5 * (self.trem_phase + 0.35).sin());

            let mut sum_l = 0.0;
            let mut sum_r = 0.0;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }

                // 1. Contact / pluck / sticky-pad excitation pulse (area-normalized for 48k/96k & velocity invariance)
                let mut exc = 0.0;
                if v.pulse_pos < v.pulse_len {
                    let u = (v.pulse_pos as f64 + 0.5) / (v.pulse_len as f64);
                    // Half-sine Hertzian pulse normalized to sample-rate-invariant impulse area
                    let area_norm = 10.0 / (v.pulse_len as f64).max(1.0);
                    exc += v.pulse_amp * area_norm * (PI * u).sin();
                    v.pulse_pos += 1;
                }
                let mut direct_transient = 0.0;
                if v.noise_env > 1e-5 {
                    let wn = v.rng.next_bipolar();
                    let n_sig = v.noise_bp.process(wn) * v.noise_amp * v.noise_env;
                    exc += n_sig;
                    direct_transient = n_sig * v.direct_noise_mix;
                    v.noise_env *= v.noise_decay;
                }
                if v.wear_noise_gain > 0.0 && v.pulse_pos < v.pulse_len + 128 {
                    exc += v.rng.next_bipolar() * v.wear_noise_gain * v.vel;
                }

                // 2. Step complex-phasor modal bank
                let mut modal_sum = 0.0;
                for m in &mut v.modes[..v.mode_count] {
                    modal_sum += m.step(exc, v.released, v.stage_decay);
                }

                // 3. Coupled Helmholtz / kettle / gourd / gu resonator
                let cav = if v.cavity_mix > 1e-5 {
                    v.cavity.process(exc * 0.45 + modal_sum * 0.14) * v.cavity_mix
                } else {
                    0.0
                };

                let mut sig = modal_sum + cav + direct_transient;

                // 4. Dual magnetic pickup comb-filter (Clavinet)
                if v.comb_mix > 1e-5 {
                    v.comb_buf[v.comb_pos] = sig;
                    let rpos = (v.comb_pos + 32 - v.comb_delay.clamp(1, 30)) & 31;
                    let delayed = v.comb_buf[rpos];
                    v.comb_pos = (v.comb_pos + 1) & 31;
                    sig = sig * (1.0 - 0.35 * v.comb_mix) - delayed * (0.45 * v.comb_mix);
                }

                // 5. Passive electromagnetic pickup flux nonlinearity (Pianet T & Clavinet)
                if v.pickup_drive > 1e-5 {
                    let d = v.pickup_drive;
                    let x = sig * (1.0 + 0.5 * d);
                    // Asymmetric even+odd magnetic flux transfer
                    sig = (x + 0.22 * d * x * x).tanh() / (1.0 + 0.35 * d);
                }

                // 5b. Envelope-following Resonant Auto-Wah SVF (Clavinet)
                if v.autowah.active {
                    sig = v.autowah.process(self.fs, sig);
                }

                // 6. Amplitude-gated mirliton / shell metallic buzz (Kalimba)
                if v.buzz_amount > 1e-5 {
                    v.env_track = 0.992 * v.env_track + 0.008 * sig.abs();
                    let thresh = 0.025;
                    if v.env_track > thresh {
                        let excess = ((v.env_track - thresh) * 6.0).min(1.0);
                        let rattle = v.buzz_bp.process(v.rng.next_bipolar() * sig.signum());
                        sig += rattle * v.buzz_amount * excess * 0.28;
                    }
                }

                // 7. Mechanical release transient (Harpsichord jack-return / Clavinet damper)
                if v.rel_env > 1e-5 {
                    let rn = v.rel_bp.process(v.rng.next_bipolar()) * v.rel_amp * v.rel_env;
                    sig += rn;
                    v.rel_env *= v.rel_decay;
                }

                sum_l += sig * v.pan_l;
                sum_r += sig * v.pan_r;

                // Auto-retire silent voices (periodic cheap check)
                if i & 63 == 0 && v.pulse_pos >= v.pulse_len && v.energy() < 1e-11 {
                    v.active = false;
                }
            }

            // Apply stereo tremolo
            let mut eq_l = sum_l * trem_l;
            let mut eq_r = sum_r * trem_r;

            // Body / pickup / resonator stereo EQ + tone lowpass
            for b in &mut self.eq_l {
                eq_l = b.process(eq_l);
            }
            for b in &mut self.eq_r {
                eq_r = b.process(eq_r);
            }
            eq_l = self.lp_l.process(eq_l);
            eq_r = self.lp_r.process(eq_r);

            // Stage ambience + DC blocking + soft ceiling
            let (amb_l, amb_r) = self.reverb.process_stereo(eq_l, eq_r);
            let dl = self.dc_l.process(amb_l * master_gain);
            let dr = self.dc_r.process(amb_r * master_gain);

            out_l[i] = dl.tanh() as f32;
            out_r[i] = dr.tanh() as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 48_000.0;

    const ALL_KINDS: [(HistoricKeyKind, u8, &str); 8] = [
        (HistoricKeyKind::PianetT, 60, "PianetT"),
        (HistoricKeyKind::Harpsichord, 60, "Harpsichord"),
        (HistoricKeyKind::Clavinet, 52, "Clavinet"),
        (HistoricKeyKind::Timpani, 43, "Timpani"),
        (HistoricKeyKind::Xylophone, 72, "Xylophone"),
        (HistoricKeyKind::Glockenspiel, 79, "Glockenspiel"),
        (HistoricKeyKind::Kalimba, 62, "Kalimba"),
        (HistoricKeyKind::Handpan, 57, "Handpan"),
    ];

    fn estimate_pitch_dft(x: &[f32], fs: f64, f_min: f64, f_max: f64) -> f64 {
        let n = x.len();
        let steps = 160usize;
        let mut best_f = f_min;
        let mut best_mag = -1.0_f64;
        for s in 0..=steps {
            let f = f_min * (f_max / f_min).powf(s as f64 / steps as f64);
            let w = TWO_PI * f / fs;
            let (mut re, mut im) = (0.0, 0.0);
            for (i, &sample) in x.iter().enumerate() {
                let win = 0.5 - 0.5 * (TWO_PI * i as f64 / n as f64).cos();
                let v = sample as f64 * win;
                let ang = w * i as f64;
                re += v * ang.cos();
                im -= v * ang.sin();
            }
            let mag = re * re + im * im;
            if mag > best_mag {
                best_mag = mag;
                best_f = f;
            }
        }
        best_f
    }

    #[test]
    fn all_eight_models_audible_finite_in_tune_at_48k_and_96k() {
        for &(kind, note, name) in &ALL_KINDS {
            for &fs in &[48_000.0, 96_000.0] {
                let mut synth = HistoricKeySynth::new(kind, fs, 42);
                synth.note_on(note, 105);
                let n = (fs * 0.40) as usize;
                let (mut l, mut r) = (vec![0.0_f32; n], vec![0.0_f32; n]);
                synth.render(&mut l, &mut r);

                assert!(
                    l.iter().chain(&r).all(|x| x.is_finite() && x.abs() <= 1.0),
                    "{name} @ {fs}Hz produced non-finite or out-of-range sample"
                );
                let peak = l
                    .iter()
                    .chain(&r)
                    .map(|x| x.abs())
                    .fold(0.0_f32, f32::max);
                let rms = (l.iter().map(|&x| (x * x) as f64).sum::<f64>() / n as f64).sqrt();
                assert!(
                    peak > 0.02 && rms > 0.002,
                    "{name} @ {fs}Hz too quiet: peak={peak}, rms={rms}"
                );

                // Pitch accuracy check at 48kHz on steady body segment (40..140ms)
                if (fs - 48_000.0).abs() < 1.0 {
                    let target_hz = 440.0 * ((note as f64 - 69.0) / 12.0).exp2();
                    let start = (fs * 0.04) as usize;
                    let end = (fs * 0.14) as usize;
                    let f_est = estimate_pitch_dft(
                        &l[start..end],
                        fs,
                        target_hz * 0.72,
                        target_hz * 1.38,
                    );
                    let cents = 1200.0 * (f_est / target_hz).log2().abs();
                    assert!(
                        cents < 45.0,
                        "{name} pitch off: expected {target_hz:.1}Hz, got {f_est:.1}Hz ({cents:.1} cents)"
                    );
                }
            }
        }
    }

    #[test]
    fn controls_round_trip_and_cc_table_valid() {
        let mut synth = HistoricKeySynth::new(HistoricKeyKind::Harpsichord, FS, 7);
        let table = synth.controls();
        assert_eq!(table.len(), 12);

        for (i, c) in table.iter().enumerate() {
            assert!(table[..i].iter().all(|o| o.id != c.id), "duplicate id {}", c.id);
            if let Some(cc) = c.cc {
                assert!(
                    !(102..=112).contains(&cc) && ![6, 38, 98, 99, 100, 101].contains(&cc) && cc < 120,
                    "control {} uses reserved CC {cc}",
                    c.id
                );
                assert!(table[..i].iter().all(|o| o.cc != c.cc), "duplicate CC {cc}");
            }
            let v0 = synth.get_control(c.id).expect("readable control");
            assert!((0.0..=1.0).contains(&v0));
            assert!(synth.set_control(c.id, 0.37));
            assert!((synth.get_control(c.id).unwrap() - 0.37).abs() < 1e-12);
            assert!(synth.set_control(c.id, v0));
            assert!((synth.get_control(c.id).unwrap() - v0).abs() < 1e-12);
        }
        assert!(!synth.set_control("nonexistent", 0.5));
        assert!(synth.get_control("nonexistent").is_none());
    }

    #[test]
    fn zero_wear_is_bit_identical_and_nonzero_wear_differs() {
        for &(kind, note, name) in &ALL_KINDS {
            let render = |wear: Option<Wear>| {
                let mut synth = HistoricKeySynth::new(kind, FS, 19);
                if let Some(w) = wear {
                    synth.set_wear(w);
                }
                synth.note_on(note, 100);
                let (mut l, mut r) = (vec![0.0_f32; 9_600], vec![0.0_f32; 9_600]);
                synth.render(&mut l, &mut r);
                (l, r)
            };

            let (mint_l, mint_r) = render(None);
            let (zero_l, zero_r) = render(Some(Wear::new(0.0, 99)));
            assert_eq!(mint_l, zero_l, "{name}: zero wear changed left channel");
            assert_eq!(mint_r, zero_r, "{name}: zero wear changed right channel");

            let (aged_l, _) = render(Some(Wear::new(0.75, 99)));
            let diff: f64 = mint_l
                .iter()
                .zip(&aged_l)
                .map(|(&a, &b)| ((a - b) as f64).abs())
                .sum::<f64>()
                / mint_l.len() as f64;
            assert!(diff > 1e-4, "{name}: nonzero wear had negligible effect ({diff})");
        }
    }

    #[test]
    fn harpsichord_coupler_timpani_gliss_and_pianet_velocity() {
        // 1. Harpsichord 4' coupler adds upper-octave energy
        let render_hf = |coupler: f64| {
            let mut s = HistoricKeySynth::new(HistoricKeyKind::Harpsichord, FS, 5);
            s.set_control("coupler_4ft", coupler);
            s.note_on(60, 100);
            let (mut l, mut r) = (vec![0.0_f32; 9_600], vec![0.0_f32; 9_600]);
            s.render(&mut l, &mut r);
            (l.windows(2).map(|w| ((w[1] - w[0]) as f64).powi(2)).sum::<f64>() / 9_599.0).sqrt()
        };
        assert!(render_hf(0.95) > render_hf(0.0) * 1.05, "Harpsichord 4' coupler should boost high energy");

        // 2. Timpani pedal glissando glides active pitch smoothly under pitch bend
        let mut timp = HistoricKeySynth::new(HistoricKeyKind::Timpani, FS, 9);
        timp.set_bend_range(5.0);
        timp.set_control("pedal_gliss", 0.15);
        timp.note_on(43, 110);
        let (mut l1, mut r1) = (vec![0.0_f32; 7_200], vec![0.0_f32; 7_200]);
        timp.render(&mut l1, &mut r1);
        timp.pitch_bend(16_383); // +5 semitones
        let (mut l2, mut r2) = (vec![0.0_f32; 14_400], vec![0.0_f32; 14_400]);
        timp.render(&mut l2, &mut r2);
        let f_before = estimate_pitch_dft(&l1[2400..6800], FS, 70.0, 140.0);
        let f_after = estimate_pitch_dft(&l2[7200..13600], FS, 90.0, 190.0);
        assert!(
            f_after > f_before * 1.18,
            "Timpani pedal gliss should glide pitch up: before={f_before:.1}Hz, after={f_after:.1}Hz"
        );

        // 3. Pianet T velocity bloom (ff louder than pp)
        let render_rms = |vel: u8| {
            let mut p = HistoricKeySynth::new(HistoricKeyKind::PianetT, FS, 3);
            p.note_on(60, vel);
            let (mut l, mut r) = (vec![0.0_f32; 9_600], vec![0.0_f32; 9_600]);
            p.render(&mut l, &mut r);
            (l.iter().map(|&x| (x * x) as f64).sum::<f64>() / 9_600.0).sqrt()
        };
        assert!(render_rms(122) > render_rms(30) * 2.0, "Pianet T ff should be much louder than pp");
    }
}
