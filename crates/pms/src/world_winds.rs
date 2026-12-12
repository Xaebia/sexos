//! Clean-room, zero-dependency, pure-Rust World Winds, Bowed & Hand-Percussion
//! Physical Modeling Engine.
//!
//! Calibrated against strictly CC0 1.0 acoustic reference recordings in
//! `ref/world_winds/` across six distinct acoustic families:
//!
//! 1. `WorldWindKind::Bagpipes` — Great Highland Bagpipes: conical double-reed
//!    chanter with Highland grace-note ornaments (*cuts*/*doublings*) +
//!    continuous 1-bass & 2-tenor beat-tuned cylindrical single-reed drones.
//! 2. `WorldWindKind::Shakuhachi` — Japanese Shakuhachi: breathy *utaguchi*
//!    bamboo edge-tone, airy attack *chiff*, hollow bamboo bore formants, and
//!    expressive *meri*/*kari* head-tilt pitch & timbre bending.
//! 3. `WorldWindKind::PanFlute` — Andean Pan Flute (*Siku*/*Zanka*): stopped
//!    cylindrical bamboo tubes with textbook odd-harmonic dominance (H1, H3, H5,
//!    H7; even harmonics suppressed by 25–40 dB) and breathy rim chiff.
//! 4. `WorldWindKind::Erhu` — Chinese Erhu: expressive 2-string bowed fiddle
//!    coupled to a hexagonal python-skin drum resonator with nasal vocal-like
//!    formants, lyrical portamento, and delayed vibrato.
//! 5. `WorldWindKind::Tabla` — Indian Tabla: dual-drum modal engine combining
//!    Raman's harmonic-loaded *syahi* Dayan modes (`1 : 1.5 : 2 : 2.5 : 3`) on
//!    MIDI >= 48 with Bayan bass kettle-drum wrist-heel tension pitch-bend on
//!    MIDI < 48.
//! 6. `WorldWindKind::Djembe` — West African Djembe: goblet-drum deep Helmholtz
//!    cavity bass (MIDI < 48), coupled goat-skin open tone (MIDI 48..63), and
//!    crisp high-mode edge slap (MIDI >= 64).
//!
//! Zero external crates, zero audio-thread heap allocations, full `PmsInstrument`,
//! 5-domain deterministic `Wear` (bit-identical at `amount == 0.0`), and
//! `StageAmbience`.

use crate::bowed_string::InstrumentKind;
use crate::dsp::{Biquad, DcBlocker, OnePole, PinkNoise, Rng, TWO_PI};
use crate::flute::{FluteKind, FluteSynth, TubeType};
use crate::instrument::{ControlGroup, ControlSpec, PmsInstrument};
use crate::midi::StringsSynth;
use crate::reverb::StageAmbience;
use crate::wear::{Wear, WearDomain};

const MAX_VOICES: usize = 8;
const MAX_MODES: usize = 8;
const CTRL_INTERVAL: u32 = 32;

/// The six world wind, bowed, and hand-percussion instruments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorldWindKind {
    /// Great Highland Bagpipes (conical double-reed chanter + 1-bass & 2-tenor drones + grace notes).
    Bagpipes,
    /// Japanese Shakuhachi (breathy bamboo edge-tone + meri/kari pitch bend & airy chiff).
    Shakuhachi,
    /// Andean Pan Flute (stopped-pipe odd-harmonic breathy bamboo tubes).
    PanFlute,
    /// Chinese Erhu (expressive 2-string python-skin bowed fiddle with portamento & vibrato).
    Erhu,
    /// Indian Tabla (harmonic-loaded syahi dayan modes + bass bayan wrist tension pitch-bend).
    Tabla,
    /// West African Djembe (goblet-drum Helmholtz bass + open tone + crisp edge slap).
    Djembe,
}

impl WorldWindKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Bagpipes => "bagpipes",
            Self::Shakuhachi => "shakuhachi",
            Self::PanFlute => "pan_flute",
            Self::Erhu => "erhu",
            Self::Tabla => "tabla",
            Self::Djembe => "djembe",
        }
    }

    pub fn is_percussive(self) -> bool {
        matches!(self, Self::Tabla | Self::Djembe)
    }

    fn defaults(self) -> KindDefaults {
        match self {
            Self::Bagpipes => KindDefaults {
                expression: 0.85,
                breath_noise: 0.14,
                drone_level: 0.58,
                vibrato_depth: 0.06,
                vibrato_rate: 0.42,
                portamento: 0.04,
                bend_depth: 0.55,
                slap_tone: 0.55,
                brightness: 0.62,
                room: 0.24,
                room_size: 0.60,
                volume: 0.80,
                output_gain: 0.56,
            },
            Self::Shakuhachi => KindDefaults {
                expression: 0.78,
                breath_noise: 0.62,
                drone_level: 0.0,
                vibrato_depth: 0.34,
                vibrato_rate: 0.46,
                portamento: 0.28,
                bend_depth: 0.45,
                slap_tone: 0.35,
                brightness: 0.50,
                room: 0.28,
                room_size: 0.58,
                volume: 0.82,
                output_gain: 0.82,
            },
            Self::PanFlute => KindDefaults {
                expression: 0.78,
                breath_noise: 0.42,
                drone_level: 0.0,
                vibrato_depth: 0.22,
                vibrato_rate: 0.48,
                portamento: 0.08,
                bend_depth: 0.15,
                slap_tone: 0.30,
                brightness: 0.48,
                room: 0.26,
                room_size: 0.55,
                volume: 0.82,
                output_gain: 0.88,
            },
            Self::Erhu => KindDefaults {
                expression: 0.80,
                breath_noise: 0.16,
                drone_level: 0.0,
                vibrato_depth: 0.42,
                vibrato_rate: 0.52,
                portamento: 0.36,
                bend_depth: 0.30,
                slap_tone: 0.45,
                brightness: 0.54,
                room: 0.24,
                room_size: 0.52,
                volume: 0.82,
                output_gain: 0.72,
            },
            Self::Tabla => KindDefaults {
                expression: 0.85,
                breath_noise: 0.20,
                drone_level: 0.0,
                vibrato_depth: 0.0,
                vibrato_rate: 0.40,
                portamento: 0.0,
                bend_depth: 0.55,
                slap_tone: 0.48,
                brightness: 0.52,
                room: 0.18,
                room_size: 0.42,
                volume: 0.85,
                output_gain: 0.95,
            },
            Self::Djembe => KindDefaults {
                expression: 0.85,
                breath_noise: 0.22,
                drone_level: 0.0,
                vibrato_depth: 0.0,
                vibrato_rate: 0.40,
                portamento: 0.0,
                bend_depth: 0.25,
                slap_tone: 0.50,
                brightness: 0.50,
                room: 0.20,
                room_size: 0.45,
                volume: 0.85,
                output_gain: 0.96,
            },
        }
    }
}

#[derive(Clone, Copy)]
struct KindDefaults {
    expression: f64,
    breath_noise: f64,
    drone_level: f64,
    vibrato_depth: f64,
    vibrato_rate: f64,
    portamento: f64,
    bend_depth: f64,
    slap_tone: f64,
    brightness: f64,
    room: f64,
    room_size: f64,
    volume: f64,
    output_gain: f64,
}

/// Static control table (order is NRPN index — append only).
pub const CONTROLS: &[ControlSpec] = &[
    ControlSpec::new("expression", "Expression", ControlGroup::Performance, Some(11)),
    ControlSpec::new("breath_noise", "Breath / Rosin", ControlGroup::Excitation, Some(2)),
    ControlSpec::new("drone_level", "Drone Level", ControlGroup::Resonator, Some(70)),
    ControlSpec::new("vibrato_depth", "Vibrato Depth", ControlGroup::Performance, Some(1)),
    ControlSpec::new("vibrato_rate", "Vibrato Rate", ControlGroup::Performance, Some(76)),
    ControlSpec::new("portamento", "Portamento", ControlGroup::Performance, Some(5)),
    ControlSpec::new("bend_depth", "Meri / Bayan Bend", ControlGroup::Performance, Some(71)),
    ControlSpec::new("slap_tone", "Slap / Bite", ControlGroup::Excitation, Some(72)),
    ControlSpec::new("brightness", "Brightness", ControlGroup::Resonator, Some(74)),
    ControlSpec::new("room", "Room Ambience", ControlGroup::Space, Some(91)),
    ControlSpec::new("room_size", "Room Size", ControlGroup::Space, Some(92)),
    ControlSpec::new("volume", "Master Volume", ControlGroup::Performance, Some(7)),
];

/// Damped 2nd-order modal resonator (complex-pair rotation) for Tabla & Djembe.
/// Zero trig calls per sample when stationary; supports smooth pitch bending
/// (Bayan wrist-heel tension glide) via fast rotation coefficient updates.
#[derive(Clone, Copy, Default)]
struct ModalResonator {
    re: f64,
    im: f64,
    cos_w: f64,
    sin_w: f64,
    decay: f64,
    gain: f64,
    base_hz: f64,
    active: bool,
}

impl ModalResonator {
    fn reset(&mut self) {
        self.re = 0.0;
        self.im = 0.0;
        self.active = false;
    }

    fn strike(&mut self, fs: f64, freq_hz: f64, t60_s: f64, gain: f64, impulse: f64) {
        let f = freq_hz.clamp(25.0, fs * 0.45);
        self.base_hz = f;
        let w = TWO_PI * f / fs;
        self.cos_w = w.cos();
        self.sin_w = w.sin();
        // t60 decay: r^(t60 * fs) = 0.001 => r = exp(-6.907755 / (t60 * fs))
        self.decay = (-6.907755 / (t60_s.max(0.015) * fs)).exp();
        self.gain = gain;
        // Inject impulse with slight initial state blending so re-strikes don't click
        self.re = self.re * 0.15 + impulse;
        self.im = self.im * 0.15;
        self.active = true;
    }

    #[inline]
    fn retune(&mut self, fs: f64, freq_mult: f64) {
        let f = (self.base_hz * freq_mult).clamp(25.0, fs * 0.45);
        let w = TWO_PI * f / fs;
        self.cos_w = w.cos();
        self.sin_w = w.sin();
    }

    #[inline]
    fn tick(&mut self) -> f64 {
        if !self.active {
            return 0.0;
        }
        let nr = (self.re * self.cos_w - self.im * self.sin_w) * self.decay;
        let ni = (self.re * self.sin_w + self.im * self.cos_w) * self.decay;
        self.re = nr;
        self.im = ni;
        if nr.abs() + ni.abs() < 1e-10 {
            self.re = 0.0;
            self.im = 0.0;
            self.active = false;
            return 0.0;
        }
        ni * self.gain
    }
}

/// Continuous Highland Bagpipe drone bank: 1 bass drone (G2 ~ 98 Hz) +
/// 2 slightly beat-detuned tenor drones (G3 ~ 196 Hz ± 2.4 cents).
struct BagpipeDrones {
    phase: [f64; 3],
    env: f64,
    formant: Biquad,
    lp: Biquad,
    hp: Biquad,
}

impl BagpipeDrones {
    fn new(fs: f64) -> Self {
        Self {
            phase: [0.0, 0.31, 0.67],
            env: 0.0,
            // Warm cylindrical drone stock resonance (~589 Hz measured on freepats drone_G3_3)
            formant: Biquad::peaking(fs, 589.0, 2.2, 6.0),
            lp: Biquad::lowpass(fs, 2600.0, 0.707),
            hp: Biquad::highpass(fs, 80.0, 0.707),
        }
    }

    fn reset(&mut self) {
        self.env = 0.0;
        self.formant.reset();
        self.lp.reset();
        self.hp.reset();
    }

    #[inline]
    fn tick(
        &mut self,
        fs: f64,
        tonic_hz: f64,
        target_env: f64,
        wear_detune_cents: [f64; 3],
    ) -> f64 {
        // Bag inflation / deflation envelope
        let coeff = if target_env > self.env {
            1.0 - (-1.0 / (0.14 * fs)).exp()
        } else {
            1.0 - (-1.0 / (0.28 * fs)).exp()
        };
        self.env += (target_env - self.env) * coeff;
        if self.env < 1e-5 {
            return 0.0;
        }

        // 1 bass (1x tonic ~98 Hz), 2 tenors (2x tonic ~196 Hz, ±2.4 cents for natural shimmer)
        let ratios = [1.0, 2.0 * (2.4_f64 / 1200.0).exp2(), 2.0 * (-2.4_f64 / 1200.0).exp2()];
        let gains = [0.68, 0.34, 0.34];
        let mut sum = 0.0;

        for i in 0..3 {
            let f = tonic_hz * ratios[i] * (wear_detune_cents[i] / 1200.0).exp2();
            self.phase[i] += f / fs;
            if self.phase[i] >= 1.0 {
                self.phase[i] -= 1.0;
            }
            let p = self.phase[i] * TWO_PI;
            // Cylindrical single-reed odd-dominant spectrum calibrated to drone_G3_3.wav:
            // H1=-3.4 dB, H2=-8.3 dB, H3=0 dB, H4=-38 dB, H5=-10 dB, H6=-10 dB, H8=-9 dB
            let s = 0.68 * p.sin()
                + 0.36 * (2.0 * p).sin()
                + 0.96 * (3.0 * p).sin()
                + 0.31 * (5.0 * p).sin()
                + 0.28 * (6.0 * p).sin()
                + 0.22 * (8.0 * p).sin();
            sum += s * gains[i];
        }

        let shaped = self.hp.process(self.lp.process(self.formant.process(sum)));
        shaped * self.env * 0.34
    }
}

/// Per-voice state for Bagpipes, Tabla, and Djembe (fixed size, zero heap allocs).
struct WorldVoice {
    active: bool,
    held: bool,
    sustained: bool,
    note: u8,
    age: u64,
    velocity: f64,

    // Pitch / portamento / ornament state (Bagpipes)
    cur_hz: f64,
    target_hz: f64,
    phase: f64,
    vib_phase: f64,
    note_time: f64,

    // Bagpipes grace-note timer & pitch offset
    grace_remaining: f64,
    grace_semitones: f64,

    // Sustained amplitude envelope (Bagpipes)
    amp_env: f64,

    // Per-voice noise & breath/transient filters (Bagpipes)
    noise_bp1: Biquad,
    voice_lp: OnePole,

    // Percussion modal bank (Tabla Dayan/Bayan & Djembe Bass/Tone/Slap)
    modes: [ModalResonator; MAX_MODES],
    num_modes: usize,
    is_bayan: bool,
    bayan_bend_env: f64,
    bayan_bend_phase: f64,
    transient_env: f64,
    transient_bp: Biquad,

    // Deterministic per-voice wear offsets (zero when wear.is_mint())
    wear_cents: f64,
    wear_buzz: f64,

    // Per-note MPE state (zero heap allocations)
    note_bend_st: f64,
    note_timbre: f64,
    poly_press: f64,
    release_vel: f64,

    // Pan position (-1..1)
    pan: f64,
}

impl WorldVoice {
    fn new(fs: f64) -> Self {
        let mut voice_lp = OnePole::new();
        voice_lp.set_cutoff(fs, 8000.0);
        Self {
            active: false,
            held: false,
            sustained: false,
            note: 60,
            age: 0,
            velocity: 0.0,
            cur_hz: 440.0,
            target_hz: 440.0,
            phase: 0.0,
            vib_phase: 0.0,
            note_time: 0.0,
            grace_remaining: 0.0,
            grace_semitones: 0.0,
            amp_env: 0.0,
            noise_bp1: Biquad::bandpass_peak(fs, 1600.0, 2.5),
            voice_lp,
            modes: [ModalResonator::default(); MAX_MODES],
            num_modes: 0,
            is_bayan: false,
            bayan_bend_env: 0.0,
            bayan_bend_phase: 0.0,
            transient_env: 0.0,
            transient_bp: Biquad::bandpass_peak(fs, 900.0, 1.4),
            wear_cents: 0.0,
            wear_buzz: 0.0,
            note_bend_st: 0.0,
            note_timbre: 0.5,
            poly_press: 0.0,
            release_vel: 0.5,
            pan: 0.0,
        }
    }

    fn clear(&mut self) {
        self.active = false;
        self.held = false;
        self.sustained = false;
        self.amp_env = 0.0;
        self.transient_env = 0.0;
        self.bayan_bend_env = 0.0;
        self.grace_remaining = 0.0;
        self.note_bend_st = 0.0;
        self.note_timbre = 0.5;
        self.poly_press = 0.0;
        self.release_vel = 0.5;
        self.noise_bp1.reset();
        self.transient_bp.reset();
        self.voice_lp.reset();
        for m in &mut self.modes {
            m.reset();
        }
    }
}

/// Shared body/resonator formant bank (4 peaking filters + highpass + lowpass + high-shelf).
struct BodyFilterBank {
    hp: Biquad,
    f1: Biquad,
    f2: Biquad,
    f3: Biquad,
    f4: Biquad,
    hs: Biquad,
    lp: Biquad,
}

impl BodyFilterBank {
    fn new(kind: WorldWindKind, fs: f64, brightness: f64, structure_wear: f64) -> Self {
        let mut bank = Self {
            hp: Biquad::bypass(),
            f1: Biquad::bypass(),
            f2: Biquad::bypass(),
            f3: Biquad::bypass(),
            f4: Biquad::bypass(),
            hs: Biquad::bypass(),
            lp: Biquad::bypass(),
        };
        bank.update(kind, fs, brightness, structure_wear);
        bank
    }

    fn update(&mut self, kind: WorldWindKind, fs: f64, brightness: f64, structure_wear: f64) {
        let br = brightness.clamp(0.0, 1.0);
        // Subtle structural resonance shift under wear (0.0 when mint -> bit-identical)
        let w_shift = 1.0 + structure_wear * 0.06;
        let (hp_hz, f1, f2, f3, f4, hs_hz, hs_db, lp_hz) = match kind {
            WorldWindKind::Bagpipes => (
                // Calibrated to freepats/bagpipe (Body:-8.6, Pres:-2.1, Bril:-10.0, Air:-19.0)
                240.0,
                (1280.0 * w_shift, 1.6, 3.2),
                (1920.0 * w_shift, 1.7, 7.8),
                (2340.0 * w_shift, 1.9, 4.8),
                (5800.0, 1.0, 10.5 + (br - 0.5) * 6.0),
                9500.0,
                4.5 + (br - 0.5) * 6.0,
                16500.0 + br * 3500.0,
            ),
            WorldWindKind::Shakuhachi => (
                // Calibrated to PhonosUPF shakuhachi (open bamboo bore + airy utaguchi rim hiss)
                55.0,
                (310.0 * w_shift, 1.0, -1.5),
                (920.0 * w_shift, 1.2, 1.5),
                (2150.0 * w_shift, 1.1, 3.0),
                (5000.0, 0.9, 5.5 + (br - 0.5) * 5.5),
                8500.0,
                4.0 + (br - 0.5) * 5.5,
                16500.0 + br * 3000.0,
            ),
            WorldWindKind::PanFlute => (
                // Calibrated to Andean Zanka & PanFlute (stopped-pipe warm fundamental + gentle rim air)
                45.0,
                (160.0 * w_shift, 0.85, 10.0),
                (440.0 * w_shift, 1.0, -5.5),
                (1500.0, 1.0, 2.0),
                (4800.0, 1.0, 3.0 + (br - 0.5) * 5.0),
                8000.0,
                1.5 + (br - 0.5) * 5.5,
                15500.0 + br * 3000.0,
            ),
            WorldWindKind::Erhu => (
                // Hexagonal python-skin drum-membrane body resonator calibrated to ref/world_winds/erhu/
                // (focused 875 Hz python-skin nasal/vocal formant, tamed low-mid & violin 1.9 kHz hill)
                410.0,
                (380.0 * w_shift, 0.9, -4.5),
                (875.0 * w_shift, 2.0, 11.0),
                (1950.0 * w_shift, 1.1, -3.5),
                (4600.0, 1.1, 3.0 + (br - 0.5) * 5.0),
                8200.0,
                7.5 + (br - 0.5) * 6.0,
                15500.0 + br * 3500.0,
            ),
            WorldWindKind::Tabla => (
                // Calibrated to CC0 Tabla (Sub:-32.0, Warm:-5.2, Mud:-8.3, Body:-12.8, Pres:-28.3, Bril:-45.5, Air:-47.5)
                35.0,
                (115.0 * w_shift, 1.1, 3.0),
                (348.0 * w_shift, 1.6, 4.0),
                (755.0 * w_shift, 1.8, 2.2),
                (2600.0, 1.0, 7.5 + (br - 0.5) * 6.0),
                6800.0,
                3.5 + (br - 0.5) * 6.0,
                15500.0 + br * 4000.0,
            ),
            WorldWindKind::Djembe => (
                // Calibrated to CC0 Djembe (Sub:-35.8, Warm:-4.5, Mud:-11.5, Body:-19.1, Pres:-33.7, Bril:-49.0, Air:-59.5)
                38.0,
                (82.0 * w_shift, 1.3, 4.2),
                (375.0 * w_shift, 1.5, 2.8),
                (1100.0 * w_shift, 1.3, 1.5),
                (3200.0, 1.2, -1.0 + (br - 0.5) * 6.0),
                6500.0,
                -5.0 + (br - 0.5) * 6.0,
                11500.0 + br * 5000.0,
            ),
        };

        self.hp.set_coeffs_from(Biquad::highpass(fs, hp_hz, 0.707));
        self.f1.set_coeffs_from(Biquad::peaking(fs, f1.0, f1.1, f1.2));
        self.f2.set_coeffs_from(Biquad::peaking(fs, f2.0, f2.1, f2.2));
        self.f3.set_coeffs_from(Biquad::peaking(fs, f3.0, f3.1, f3.2));
        self.f4.set_coeffs_from(Biquad::peaking(fs, f4.0, f4.1, f4.2));
        self.hs.set_coeffs_from(Biquad::high_shelf(fs, hs_hz, 0.75, hs_db));
        self.lp.set_coeffs_from(Biquad::lowpass(fs, lp_hz, 0.707));
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.hp.process(x);
        let y = self.f1.process(y);
        let y = self.f2.process(y);
        let y = self.f3.process(y);
        let y = self.f4.process(y);
        let y = self.hs.process(y);
        self.lp.process(y)
    }

    fn reset(&mut self) {
        self.hp.reset();
        self.f1.reset();
        self.f2.reset();
        self.f3.reset();
        self.f4.reset();
        self.hs.reset();
        self.lp.reset();
    }
}

/// Pure-Rust World Winds, Bowed & Hand-Percussion Physical Modeling Synthesizer.
pub struct WorldWindSynth {
    kind: WorldWindKind,
    fs: f64,
    voices: [WorldVoice; MAX_VOICES],
    next_age: u64,
    last_hz: f64,
    has_last_note: bool,

    // Embedded SWAM-grade physical engines:
    // - Erhu -> StringsSynth (Violin bowed string + hexagonal python-skin body formants)
    // - PanFlute / Shakuhachi -> FluteSynth (Alto / VariFlute aeroacoustic jet + bamboo EQ)
    erhu_engine: Option<Box<StringsSynth>>,
    flute_engine: Option<Box<FluteSynth>>,
    meri_env: f64,

    // Bagpipes drone subsystem
    drones: BagpipeDrones,
    drone_tonic_hz: f64,

    // Shared stereo body filter banks + DC blockers
    body_l: BodyFilterBank,
    body_r: BodyFilterBank,
    dc_l: DcBlocker,
    dc_r: DcBlocker,

    // Noise sources (Bagpipes / Tabla / Djembe)
    pink: PinkNoise,
    rng: Rng,

    // Stage ambience
    ambience: StageAmbience,

    // Controls (normalized 0..1)
    expression: f64,
    breath_noise: f64,
    drone_level: f64,
    vibrato_depth: f64,
    vibrato_rate: f64,
    portamento: f64,
    bend_depth: f64,
    slap_tone: f64,
    brightness: f64,
    room: f64,
    room_size: f64,
    volume: f64,
    output_gain: f64,

    // Smoothed controls
    smooth_expr: f64,
    smooth_vol: f64,
    ctrl_countdown: u32,
    filters_dirty: bool,

    // MIDI & Tuning state
    sustain_pedal: bool,
    pitch_bend_semi: f64,
    bend_range_semi: f64,
    channel_pressure: f64,
    a4_hz: f64,
    micro_cents: [f64; 12],

    // Wear state
    wear: Wear,
}

impl WorldWindSynth {
    pub fn new(kind: WorldWindKind, sample_rate: f64) -> Self {
        let fs = sample_rate.max(8_000.0);
        let d = kind.defaults();
        let seed = match kind {
            WorldWindKind::Bagpipes => 0xBA69_19E5,
            WorldWindKind::Shakuhachi => 0x54A4_0BAC,
            WorldWindKind::PanFlute => 0x9A4F_107E,
            WorldWindKind::Erhu => 0xE2B0_5712,
            WorldWindKind::Tabla => 0x7AB1_A501,
            WorldWindKind::Djembe => 0xD3E3_BE06,
        };
        let voices = std::array::from_fn(|_| WorldVoice::new(fs));

        let erhu_engine = if kind == WorldWindKind::Erhu {
            let mut s = StringsSynth::new(InstrumentKind::Violin, fs, 1, seed);
            s.set_control("room", 0.0);
            s.set_control("distance", 0.12);
            s.set_control("mic_spread", 0.35);
            s.set_control("polyphony", 0.0);
            s.set_control("vibrato_onset", 0.45);
            s.set_control("fullness", 0.30);
            s.set_control("sympathetic", 0.14);
            s.set_control("bow_unsteady", 0.28);
            s.set_control("volume", 1.0);
            Some(Box::new(s))
        } else {
            None
        };

        let flute_engine = match kind {
            WorldWindKind::PanFlute => {
                let mut f = FluteSynth::with_kind(FluteKind::Alto, fs, seed);
                f.params.tube_type = TubeType::ClosedCylinder;
                f.params.ambience = 0.0;
                f.params.holes_noise = 0.0;
                f.params.material_absrb = 0.58;
                f.params.pipe_diameter = 0.62;
                f.params.aperture = 0.50;
                f.params.lip_coverage = 0.52;
                f.params.overblow_sens = 0.10;
                f.params.dynamic_pitch = 0.25;
                f.params.random_expression = 0.22;
                f.params.volume = 1.0;
                Some(Box::new(f))
            }
            WorldWindKind::Shakuhachi => {
                let mut f = FluteSynth::with_kind(FluteKind::VariFlute, fs, seed);
                f.params.tube_type = TubeType::OpenCylinder;
                f.params.ambience = 0.0;
                f.params.holes_noise = 0.05;
                f.params.material_absrb = 0.64;
                f.params.pipe_diameter = 0.66;
                f.params.aperture = 0.45;
                f.params.lip_coverage = 0.50;
                f.params.overblow_sens = 0.16;
                f.params.dynamic_pitch = 0.42;
                f.params.random_expression = 0.28;
                f.params.volume = 1.0;
                Some(Box::new(f))
            }
            _ => None,
        };

        let mut ambience = StageAmbience::new(fs);
        ambience.amount = d.room;
        ambience.room_size = 0.40 + d.room_size * 0.95;
        ambience.damping = 0.50;
        ambience.update();

        let mut synth = Self {
            kind,
            fs,
            voices,
            next_age: 1,
            last_hz: 440.0,
            has_last_note: false,
            erhu_engine,
            flute_engine,
            meri_env: 0.0,
            drones: BagpipeDrones::new(fs),
            drone_tonic_hz: 98.0, // G2 (matches CC0 freepats/bagpipe in G)
            body_l: BodyFilterBank::new(kind, fs, d.brightness, 0.0),
            body_r: BodyFilterBank::new(kind, fs, d.brightness, 0.0),
            dc_l: DcBlocker::new(fs, 18.0),
            dc_r: DcBlocker::new(fs, 18.0),
            pink: PinkNoise::new(seed),
            rng: Rng::new(seed ^ 0x55AA_33CC),
            ambience,
            expression: d.expression,
            breath_noise: d.breath_noise,
            drone_level: d.drone_level,
            vibrato_depth: d.vibrato_depth,
            vibrato_rate: d.vibrato_rate,
            portamento: d.portamento,
            bend_depth: d.bend_depth,
            slap_tone: d.slap_tone,
            brightness: d.brightness,
            room: d.room,
            room_size: d.room_size,
            volume: d.volume,
            output_gain: d.output_gain,
            smooth_expr: d.expression,
            smooth_vol: d.volume,
            ctrl_countdown: 0,
            filters_dirty: false,
            sustain_pedal: false,
            pitch_bend_semi: 0.0,
            bend_range_semi: 2.0,
            channel_pressure: 0.0,
            a4_hz: 440.0,
            micro_cents: [0.0; 12],
            wear: Wear::default(),
        };
        synth.sync_embedded_controls();
        synth
    }

    /// Synchronize WorldWindSynth controls into embedded StringsSynth (Erhu) or FluteSynth (PanFlute / Shakuhachi).
    fn sync_embedded_controls(&mut self) {
        if let Some(ref mut erhu) = self.erhu_engine {
            let cc11 = (self.expression * 127.0).round().clamp(12.0, 127.0) as u8;
            erhu.control_change(11, cc11);
            erhu.set_control("dynamics", 0.56);
            erhu.set_control("bow_noise", self.breath_noise);
            erhu.set_control("vibrato_depth", (self.vibrato_depth * 0.85).clamp(0.0, 1.0));
            erhu.set_control("vibrato_rate", self.vibrato_rate);
            erhu.set_control("portamento_time", self.portamento);
            erhu.set_control("bow_pressure", (0.36 + 0.34 * self.slap_tone).clamp(0.0, 1.0));
            erhu.set_control("attack", (0.32 + 0.36 * self.slap_tone).clamp(0.0, 1.0));
            erhu.set_control("brightness", (0.35 + 0.50 * self.brightness).clamp(0.0, 1.0));
            erhu.set_control("bow_position", (0.44 + 0.24 * self.brightness).clamp(0.0, 1.0));
        }
        if let Some(ref mut flute) = self.flute_engine {
            let is_pan = self.kind == WorldWindKind::PanFlute;
            let p = &mut flute.params;
            p.expression = (self.expression + self.channel_pressure * 0.22).clamp(0.12, 1.0);
            p.vibrato_rate = 3.2 + self.vibrato_rate * 4.5;
            p.vibrato_depth = self.vibrato_depth * if is_pan { 26.0 } else { 42.0 };
            p.vibrato_random = if self.vibrato_depth > 0.01 { 0.28 } else { 0.0 };
            p.portamento_ms = self.portamento * self.portamento * if is_pan { 120.0 } else { 220.0 };
            p.tongue = (0.20 + 0.65 * self.slap_tone).clamp(0.0, 1.0);
            p.formant = (0.38 + 0.24 * self.brightness).clamp(0.0, 1.0);
            p.hi_eq_boost = (0.35 + 0.50 * self.brightness).clamp(0.0, 1.0);
            if is_pan {
                p.breath_noise = (0.24 + 0.55 * self.breath_noise).clamp(0.0, 1.0);
                p.air_tone = (0.46 + 0.34 * self.breath_noise).clamp(0.0, 1.0);
                p.breath_hiss = (0.24 + 0.44 * self.breath_noise).clamp(0.0, 1.0);
                p.dynamic_pitch = if self.bend_depth > 0.01 { 0.18 + 0.35 * self.bend_depth } else { 0.0 };
            } else {
                // Shakuhachi: rich utaguchi bamboo air + expressive meri/kari head-tilt
                p.breath_noise = (0.36 + 0.62 * self.breath_noise).clamp(0.0, 1.0);
                p.air_tone = (0.54 + 0.38 * self.breath_noise).clamp(0.0, 1.0);
                p.breath_hiss = (0.46 + 0.52 * self.breath_noise).clamp(0.0, 1.0);
                p.dynamic_pitch = if self.bend_depth > 0.01 { 0.30 + 0.50 * self.bend_depth } else { 0.0 };
            }
        }
    }

    pub fn kind(&self) -> WorldWindKind {
        self.kind
    }

    #[inline]
    fn note_to_hz(&self, note: u8) -> f64 {
        let pc = (note % 12) as usize;
        let semis = (note as f64 - 69.0) + self.micro_cents[pc] / 100.0;
        self.a4_hz * (semis / 12.0).exp2()
    }

    fn allocate_voice(&mut self, note: u8) -> usize {
        // For monophonic-legato instruments (Bagpipes, Erhu, Shakuhachi) when portamento > 0.12,
        // reuse an active held voice if it's the same note, or allocate free slot.
        if let Some(i) = self.voices.iter().position(|v| v.active && v.note == note) {
            return i;
        }
        if let Some(i) = self.voices.iter().position(|v| !v.active) {
            return i;
        }
        // Steal oldest released voice, else oldest active voice
        let mut best = 0usize;
        let mut best_age = u64::MAX;
        let mut found_released = false;
        for (i, v) in self.voices.iter().enumerate() {
            let rel = !v.held;
            if rel && !found_released {
                found_released = true;
                best = i;
                best_age = v.age;
            } else if rel == found_released && v.age < best_age {
                best = i;
                best_age = v.age;
            }
        }
        best
    }

    fn trigger_tabla_modes(&mut self, idx: usize, note: u8, vel: f64, wear_loss: f64) {
        let fs = self.fs;
        let slap = self.slap_tone;
        let dayan_hz = self.note_to_hz(note).clamp(160.0, 880.0);
        let v = &mut self.voices[idx];
        for m in &mut v.modes {
            m.reset();
        }
        let loss_scale = 1.0 - 0.55 * wear_loss;

        if note < 48 {
            // BAYAN (Left bass kettle drum with wrist-heel tension pitch-bend!)
            // Map MIDI 36..47 naturally into 85..155 Hz range
            let base_hz = (98.0 * ((note as f64 - 40.0) / 14.0).exp2()).clamp(72.0, 175.0);
            v.is_bayan = true;
            v.bayan_bend_env = 1.0;
            v.bayan_bend_phase = 0.0;

            // Eccentric syahi bass membrane ratios calibrated to duggi_bayan_8 / tabla_da_03..07
            let ratios = [1.00, 1.88, 2.75, 3.62, 5.10];
            let gains = [1.00, 0.36 + 0.15 * slap, 0.22, 0.12 + 0.10 * slap, 0.07];
            let t60s = [0.58, 0.34, 0.22, 0.14, 0.08];
            v.num_modes = ratios.len();
            for i in 0..ratios.len() {
                v.modes[i].strike(
                    fs,
                    base_hz * ratios[i],
                    t60s[i] * loss_scale,
                    gains[i] * vel,
                    1.0,
                );
            }
            v.transient_bp.set_coeffs_from(Biquad::bandpass_peak(fs, 320.0 + slap * 450.0, 1.2));
            v.transient_env = 0.42 * vel;
            v.pan = -0.22;
        } else {
            // DAYAN (Right treble drum — Raman's harmonic-loaded syahi membrane!)
            // Map MIDI 48..84 cleanly around authentic Dayan pitch (220..520 Hz)
            let base_hz = dayan_hz;
            v.is_bayan = false;
            v.bayan_bend_env = 0.0;

            // Harmonic syahi ratios verified in tabla_na.wav (349, 521=1.50x, 703=2.01x)
            // plus upper syahi rim overtones (4.85x, 5.72x) for authentic finger-tip crispness
            let ratios = [1.00, 1.50, 2.005, 2.51, 3.01, 3.56, 4.85, 5.72];
            // slap_tone morphs between singing open Tun (strong H1) and bright rim Na (strong H2/H3)
            let h1_g = 1.00 - 0.30 * slap;
            let h2_g = 0.28 + 0.24 * slap;
            let h3_g = 0.42 + 0.36 * slap;
            let gains = [h1_g, h2_g, h3_g, 0.16 + 0.12 * slap, 0.14 + 0.15 * slap, 0.09, 0.08 + 0.08 * slap, 0.06 + 0.06 * slap];
            let damp = 1.0 - 0.35 * slap;
            let t60s = [0.56 * damp, 0.44 * damp, 0.48 * damp, 0.26, 0.22, 0.15, 0.11, 0.08];
            v.num_modes = ratios.len();
            for i in 0..ratios.len() {
                v.modes[i].strike(
                    fs,
                    base_hz * ratios[i],
                    t60s[i] * loss_scale,
                    gains[i] * vel,
                    1.0,
                );
            }
            v.transient_bp.set_coeffs_from(Biquad::bandpass_peak(fs, 1650.0 + slap * 1800.0, 1.1));
            v.transient_env = (0.58 + 0.45 * slap) * vel;
            v.pan = 0.22;
        }
    }

    fn trigger_djembe_modes(&mut self, idx: usize, note: u8, vel: f64, wear_loss: f64) {
        let fs = self.fs;
        let slap = self.slap_tone;
        let v = &mut self.voices[idx];
        for m in &mut v.modes {
            m.reset();
        }
        v.is_bayan = false;
        v.bayan_bend_env = 0.0;
        let loss_scale = 1.0 - 0.50 * wear_loss;

        if note < 48 {
            // BASS stroke: deep goblet-drum Helmholtz cavity resonance (70..105 Hz)
            let helm_hz = (82.0 * ((note as f64 - 40.0) / 18.0).exp2()).clamp(62.0, 125.0);
            let ratios = [1.00, 1.62, 2.38, 3.15];
            let gains = [1.00, 0.12, 0.06, 0.03];
            let t60s = [0.34, 0.14, 0.09, 0.05];
            v.num_modes = ratios.len();
            for i in 0..ratios.len() {
                v.modes[i].strike(
                    fs,
                    helm_hz * ratios[i],
                    t60s[i] * loss_scale,
                    gains[i] * vel,
                    1.0,
                );
            }
            v.transient_bp.set_coeffs_from(Biquad::bandpass_peak(fs, 220.0, 1.1));
            v.transient_env = 0.35 * vel;
            v.pan = -0.08;
        } else if note < 64 {
            // OPEN TONE stroke: coupled goblet Helmholtz thump (~76 Hz) + goat-skin open tone (260..450 Hz)
            let tone_hz = (340.0 * ((note as f64 - 55.0) / 16.0).exp2()).clamp(220.0, 520.0);
            let helm_hz = (74.0 * ((note as f64 - 55.0) / 28.0).exp2()).clamp(62.0, 96.0);
            let freqs = [
                helm_hz,
                tone_hz,
                tone_hz * 1.42,
                tone_hz * 2.08,
                tone_hz * 2.88,
                tone_hz * 3.65,
            ];
            let gains = [
                0.55 * (1.0 - 0.35 * slap),
                0.88,
                0.38 + 0.16 * slap,
                0.22 + 0.14 * slap,
                0.14 + 0.10 * slap,
                0.08,
            ];
            let t60s = [0.24, 0.22, 0.15, 0.11, 0.08, 0.05];
            v.num_modes = freqs.len();
            for i in 0..freqs.len() {
                v.modes[i].strike(fs, freqs[i], t60s[i] * loss_scale, gains[i] * vel, 1.0);
            }
            v.transient_bp.set_coeffs_from(Biquad::bandpass_peak(fs, 750.0 + slap * 900.0, 1.3));
            v.transient_env = (0.45 + 0.25 * slap) * vel;
            v.pan = 0.04;
        } else {
            // EDGE SLAP stroke: crisp high-mode goat-skin rim crack (375..1450 Hz)
            let slap_hz = (410.0 * ((note as f64 - 68.0) / 18.0).exp2()).clamp(310.0, 620.0);
            let freqs = [
                76.0,
                slap_hz,
                slap_hz * 1.48,
                slap_hz * 1.96,
                slap_hz * 2.68,
                slap_hz * 3.42,
            ];
            let gains = [
                0.18,
                0.78,
                0.56 + 0.20 * slap,
                0.48 + 0.22 * slap,
                0.34 + 0.18 * slap,
                0.22 + 0.15 * slap,
            ];
            let t60s = [0.12, 0.14, 0.11, 0.09, 0.065, 0.045];
            v.num_modes = freqs.len();
            for i in 0..freqs.len() {
                v.modes[i].strike(fs, freqs[i], t60s[i] * loss_scale, gains[i] * vel, 1.0);
            }
            v.transient_bp.set_coeffs_from(Biquad::bandpass_peak(fs, 1650.0 + slap * 1800.0, 1.1));
            v.transient_env = (0.72 + 0.35 * slap) * vel;
            v.pan = 0.14;
        }
    }

    pub fn render_stereo(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let fs = self.fs;
        let dt = 1.0 / fs;

        // Deterministic wear levels (strictly zero when wear.is_mint())
        let is_mint = self.wear.is_mint();
        let w_noise = if is_mint { 0.0 } else { self.wear.level(WearDomain::Noise) };
        let w_exciter = if is_mint { 0.0 } else { self.wear.level(WearDomain::Exciter) };
        let w_struct = if is_mint { 0.0 } else { self.wear.level(WearDomain::Structure) };
        let smooth_alpha = 1.0 - (-dt / 0.015).exp();

        // Embedded SWAM-grade engine path for Erhu (StringsSynth) and PanFlute / Shakuhachi (FluteSynth)
        if self.erhu_engine.is_some() || self.flute_engine.is_some() {
            if self.filters_dirty {
                self.filters_dirty = false;
                self.body_l.update(self.kind, fs, self.brightness, w_struct);
                self.body_r.update(self.kind, fs, self.brightness, w_struct);
                self.ambience.amount = self.room;
                self.ambience.room_size = 0.40 + self.room_size * 0.95;
                self.ambience.update();
            }

            let mut buf_l = [0.0_f32; 256];
            let mut buf_r = [0.0_f32; 256];
            let mut pos = 0;
            while pos < n {
                let m = (n - pos).min(256);
                buf_l[..m].fill(0.0);
                buf_r[..m].fill(0.0);

                if let Some(ref mut erhu) = self.erhu_engine {
                    PmsInstrument::render(erhu.as_mut(), &mut buf_l[..m], &mut buf_r[..m]);
                } else if let Some(ref mut flute) = self.flute_engine {
                    if self.kind == WorldWindKind::Shakuhachi && self.meri_env > 1e-4 {
                        flute.params.pitch_bend =
                            self.pitch_bend_semi - self.bend_depth * 0.72 * self.meri_env;
                        self.meri_env *= (-(m as f64) * dt / 0.145).exp();
                        if self.meri_env <= 1e-4 {
                            self.meri_env = 0.0;
                            flute.params.pitch_bend = self.pitch_bend_semi;
                        }
                    }
                    PmsInstrument::render(flute.as_mut(), &mut buf_l[..m], &mut buf_r[..m]);
                }

                for k in 0..m {
                    self.smooth_vol += (self.volume - self.smooth_vol) * smooth_alpha;
                    let dry_l = self.dc_l.process(self.body_l.process(buf_l[k] as f64));
                    let dry_r = self.dc_r.process(self.body_r.process(buf_r[k] as f64));
                    let (wet_l, wet_r) = self.ambience.process_stereo(dry_l, dry_r);
                    let gain = self.output_gain * self.smooth_vol;
                    out_l[pos + k] = (wet_l * gain).clamp(-0.98, 0.98) as f32;
                    out_r[pos + k] = (wet_r * gain).clamp(-0.98, 0.98) as f32;
                }
                pos += m;
            }
            return;
        }

        let drone_wear = if is_mint {
            [0.0; 3]
        } else {
            let wt = self.wear.level(WearDomain::Tuning);
            [
                self.wear.part_gauss(1001, 1) * wt * 14.0,
                self.wear.part_gauss(1002, 1) * wt * 14.0,
                self.wear.part_gauss(1003, 1) * wt * 14.0,
            ]
        };

        let vib_hz = 3.2 + self.vibrato_rate * 4.5;
        let porta_tau = 0.004 + self.portamento * self.portamento * 0.28;
        let porta_alpha = 1.0 - (-dt / porta_tau).exp();

        for i in 0..n {
            if self.ctrl_countdown == 0 {
                self.ctrl_countdown = CTRL_INTERVAL;
                if self.filters_dirty {
                    self.filters_dirty = false;
                    self.body_l.update(self.kind, fs, self.brightness, w_struct);
                    self.body_r.update(self.kind, fs, self.brightness, w_struct);
                    self.ambience.amount = self.room;
                    self.ambience.room_size = 0.40 + self.room_size * 0.95;
                    self.ambience.update();
                }
            } else {
                self.ctrl_countdown -= 1;
            }

            let expr_target = (self.expression + self.channel_pressure * 0.25).clamp(0.05, 1.0);
            self.smooth_expr += (expr_target - self.smooth_expr) * smooth_alpha;
            self.smooth_vol += (self.volume - self.smooth_vol) * smooth_alpha;

            let expr = self.smooth_expr;
            let pink = self.pink.next();
            let white = self.rng.next_bipolar();

            let mut sum_l = 0.0;
            let mut sum_r = 0.0;
            let mut any_held = false;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                if v.held || v.sustained {
                    any_held = true;
                }
                v.note_time += dt;

                let sample = match self.kind {
                    WorldWindKind::Bagpipes => {
                        // Fast chanter valve attack & crisp release (velocity-sensitive via MPE release_vel)
                        let target = if v.held || v.sustained { v.velocity } else { 0.0 };
                        let rel_tau = (0.048 - 0.032 * v.release_vel).clamp(0.012, 0.065);
                        let tau = if target > v.amp_env { 0.012 } else { rel_tau };
                        v.amp_env += (target - v.amp_env) * (1.0 - (-dt / tau).exp());
                        if !v.held && !v.sustained && v.amp_env < 1e-4 {
                            v.active = false;
                            continue;
                        }

                        // Portamento + Highland grace-note ornament blip
                        v.cur_hz += (v.target_hz - v.cur_hz) * porta_alpha;
                        let grace_semi = if v.grace_remaining > 0.0 {
                            v.grace_remaining -= dt;
                            v.grace_semitones
                        } else {
                            0.0
                        };

                        v.vib_phase += TWO_PI * vib_hz * dt;
                        if v.vib_phase >= TWO_PI {
                            v.vib_phase -= TWO_PI;
                        }
                        let vib_semi = self.vibrato_depth * 0.18 * v.vib_phase.sin();
                        let total_semi = self.pitch_bend_semi
                            + v.note_bend_st
                            + grace_semi
                            + vib_semi
                            + v.wear_cents * 0.01;
                        let f = (v.cur_hz * (total_semi / 12.0).exp2()).clamp(60.0, fs * 0.42);

                        v.phase += f * dt;
                        if v.phase >= 1.0 {
                            v.phase -= 1.0;
                        }
                        let p = v.phase * TWO_PI;

                        // Conical double-reed pulse + sharp asymmetric reed-slit nonlinearity
                        // Generates authentic bright harmonic comb through 12+ kHz
                        let voice_expr = (expr + v.poly_press * 0.25).clamp(0.05, 1.0);
                        let bite = (3.2
                            + self.slap_tone * 3.5
                            + voice_expr * 2.0
                            + (v.note_timbre - 0.5) * 2.2
                            - w_exciter * 0.5)
                            .max(0.5);
                        let pulse = (bite * p.sin() + 0.65 * (2.0 * p).cos() + 0.45 * (3.0 * p).sin()).tanh();
                        // Sharp conical double-reed click/edge component
                        let edge = ((bite * 2.4) * (p - 0.35).sin()).tanh() - ((bite * 2.4) * (p + 0.35).sin()).tanh();
                        let reed = pulse
                            + 0.58 * edge
                            + 0.46 * (2.0 * p).sin()
                            + 0.62 * (3.0 * p).sin()
                            + 0.44 * (4.0 * p).sin()
                            + 0.30 * (5.0 * p).sin()
                            + 0.22 * (6.0 * p).sin()
                            + 0.16 * (8.0 * p).sin()
                            + 0.12 * (10.0 * p).sin()
                            + 0.09 * (12.0 * p).sin();
                        let reed_air = (v.noise_bp1.process(pink) + white * 0.28)
                            * (self.breath_noise * 0.32 + w_noise * 0.14);
                        let raw = (reed * 0.26 + reed_air) * v.amp_env * (0.45 + 0.55 * voice_expr);
                        v.voice_lp.process(raw)
                    }

                    WorldWindKind::Shakuhachi | WorldWindKind::PanFlute | WorldWindKind::Erhu => 0.0,

                    WorldWindKind::Tabla | WorldWindKind::Djembe => {
                        // Bayan wrist-heel tension pitch-bend envelope + per-note MPE pitch/pressure
                        let mut swell = 0.0;
                        let mut retune_needed = false;
                        if v.is_bayan && v.bayan_bend_env > 1e-4 {
                            v.bayan_bend_phase += dt;
                            v.bayan_bend_env *= (-dt / 0.14).exp();
                            // Smooth rising then settling wrist pressure curve
                            swell = (1.0 - (-v.bayan_bend_phase / 0.035).exp()) * v.bayan_bend_env;
                            retune_needed = true;
                        }
                        if v.note_bend_st.abs() > 1e-4 || v.poly_press > 1e-4 {
                            retune_needed = true;
                        }
                        if retune_needed {
                            let bend_semi = self.bend_depth * 4.5 * swell
                                + self.pitch_bend_semi
                                + v.note_bend_st
                                + (self.channel_pressure + v.poly_press).clamp(0.0, 1.0) * 3.0;
                            let mult = (bend_semi / 12.0).exp2();
                            for m in 0..v.num_modes {
                                v.modes[m].retune(fs, mult);
                            }
                        }

                        let mut modal_sum = 0.0;
                        let mut any_mode = false;
                        for m in 0..v.num_modes {
                            if v.modes[m].active {
                                any_mode = true;
                                modal_sum += v.modes[m].tick();
                            }
                        }

                        // Finger/palm skin impact transient (body slap + crisp high-frequency skin snap)
                        let mut trans = 0.0;
                        if v.transient_env > 1e-5 {
                            let snap_gain = if self.kind == WorldWindKind::Tabla {
                                0.16 + 0.22 * self.slap_tone
                            } else {
                                0.08 + 0.14 * self.slap_tone
                            };
                            let slap_snap = white * snap_gain;
                            trans = (v.transient_bp.process(white) + slap_snap) * v.transient_env;
                            let decay_tau = if self.kind == WorldWindKind::Tabla { 0.011 } else { 0.0052 };
                            v.transient_env *= (-dt / decay_tau).exp();
                        }

                        if !any_mode && v.transient_env <= 1e-5 {
                            v.active = false;
                            continue;
                        }

                        // Soft membrane saturation at high velocity (MPE timbre scales brightness/drive)
                        let timbre_scale = (1.0 + 0.30 * (v.note_timbre - 0.5)).clamp(0.65, 1.35);
                        let combined = (modal_sum * 0.68 + trans * 0.62 * timbre_scale) * (0.45 + 0.55 * expr);
                        (combined * 1.15).tanh() * 0.88
                    }
                };

                // Optional subtle wear buzz on aged reeds/skins (strictly zero when mint)
                let out_v = if is_mint {
                    sample
                } else {
                    sample + v.wear_buzz * sample * sample * sample * 0.25
                };

                let pan_l = (0.7071 * (1.0 - v.pan * 0.45)).clamp(0.2, 1.0);
                let pan_r = (0.7071 * (1.0 + v.pan * 0.45)).clamp(0.2, 1.0);
                sum_l += out_v * pan_l;
                sum_r += out_v * pan_r;
            }

            // Body/resonator formant shaping + DC blocking
            let mut dry_l = self.dc_l.process(self.body_l.process(sum_l));
            let mut dry_r = self.dc_r.process(self.body_r.process(sum_r));

            // Bagpipes continuous 1-bass + 2-tenor beat-tuned drones (mixed post-chanter-HP so
            // 98 Hz bass drone & 196 Hz tenor drones keep their full cylindrical warmth!)
            if self.kind == WorldWindKind::Bagpipes && self.drone_level > 1e-4 {
                let target_drone = if any_held {
                    self.drone_level * (0.55 + 0.45 * expr)
                } else {
                    0.0
                };
                let drone = self.drones.tick(fs, self.drone_tonic_hz, target_drone, drone_wear);
                dry_l += drone * 0.72;
                dry_r += drone * 0.68;
            }

            // Stage ambience
            let (wet_l, wet_r) = self.ambience.process_stereo(dry_l, dry_r);

            let gain = self.output_gain * self.smooth_vol;
            out_l[i] = (wet_l * gain).clamp(-0.98, 0.98) as f32;
            out_r[i] = (wet_r * gain).clamp(-0.98, 0.98) as f32;
        }
    }
}

impl PmsInstrument for WorldWindSynth {
    fn note_on(&mut self, note: u8, velocity: u8) {
        if velocity == 0 {
            self.note_off(note);
            return;
        }
        if let Some(ref mut erhu) = self.erhu_engine {
            erhu.note_on(note, velocity);
            return;
        }
        if let Some(ref mut flute) = self.flute_engine {
            if self.kind == WorldWindKind::Shakuhachi {
                self.meri_env = if self.bend_depth > 0.01 { 1.0 } else { 0.0 };
                flute.params.pitch_bend =
                    self.pitch_bend_semi - self.bend_depth * 0.72 * self.meri_env;
            }
            flute.note_on(note, velocity);
            return;
        }
        let vel = (velocity as f64 / 127.0).clamp(0.05, 1.0);
        let idx = self.allocate_voice(note);
        let hz = self.note_to_hz(note);

        let is_mint = self.wear.is_mint();
        let w_cents = if is_mint {
            0.0
        } else {
            self.wear.part_gauss(note as u32, 11) * self.wear.level(WearDomain::Tuning) * 18.0
        };
        let w_loss = if is_mint {
            0.0
        } else {
            self.wear.level(WearDomain::Loss) * (0.4 + 0.6 * self.wear.fault(note as u32, 12, WearDomain::Loss, 0.25))
        };
        let w_buzz = if is_mint {
            0.0
        } else {
            self.wear.fault(note as u32, 13, WearDomain::Noise, 0.35) * self.wear.level(WearDomain::Noise)
        };

        let start_hz = if self.has_last_note && self.portamento > 0.02 && !self.kind.is_percussive() {
            self.last_hz
        } else {
            hz
        };
        self.last_hz = hz;
        self.has_last_note = true;

        self.next_age += 1;
        let age = self.next_age;
        let fs = self.fs;
        let kind = self.kind;
        let bend_depth = self.bend_depth;
        let brightness = self.brightness;

        {
            let v = &mut self.voices[idx];
            v.active = true;
            v.held = true;
            v.sustained = false;
            v.note = note;
            v.age = age;
            v.velocity = vel;
            v.target_hz = hz;
            v.cur_hz = start_hz;
            v.note_time = 0.0;
            v.wear_cents = w_cents;
            v.wear_buzz = w_buzz;
            v.note_bend_st = 0.0;
            v.note_timbre = 0.5;
            v.poly_press = 0.0;
            v.release_vel = 0.5;

            v.pan = match kind {
                WorldWindKind::Bagpipes => 0.04,
                _ => 0.0,
            };

            if kind == WorldWindKind::Bagpipes {
                // Highland grace-note ornament (20..26 ms high cut)
                v.grace_remaining = if bend_depth > 0.05 { 0.018 + 0.010 * bend_depth } else { 0.0 };
                v.grace_semitones = 3.0 + 2.0 * bend_depth;
                v.noise_bp1.set_coeffs_from(Biquad::bandpass_peak(fs, 2200.0, 2.2));
                v.voice_lp.set_cutoff(fs, 11000.0 + brightness * 6500.0);
            }
        }

        if kind == WorldWindKind::Tabla {
            self.trigger_tabla_modes(idx, note, vel, w_loss);
        } else if kind == WorldWindKind::Djembe {
            self.trigger_djembe_modes(idx, note, vel, w_loss);
        }
    }

    fn note_off(&mut self, note: u8) {
        self.note_off_velocity(note, 64);
    }

    fn note_off_velocity(&mut self, note: u8, velocity: u8) {
        if let Some(ref mut erhu) = self.erhu_engine {
            erhu.note_off_velocity(note, velocity);
            return;
        }
        if let Some(ref mut flute) = self.flute_engine {
            flute.note_off_velocity(note, velocity);
            return;
        }
        let rel_vel = (velocity as f64 / 127.0).clamp(0.0, 1.0);
        if self.kind.is_percussive() {
            // Hand drums ring naturally after strike; just mark unheld
            for v in &mut self.voices {
                if v.active && v.note == note {
                    v.held = false;
                    v.release_vel = rel_vel;
                }
            }
            return;
        }
        for v in &mut self.voices {
            if v.active && v.note == note && v.held {
                v.held = false;
                v.release_vel = rel_vel;
                if self.sustain_pedal {
                    v.sustained = true;
                }
            }
        }
    }

    fn control_change(&mut self, cc: u8, value: u8) {
        let norm = (value as f64 / 127.0).clamp(0.0, 1.0);
        match cc {
            1 => {
                self.set_control("vibrato_depth", norm);
            }
            2 => {
                self.set_control("breath_noise", norm);
            }
            5 => {
                self.set_control("portamento", norm);
            }
            7 => {
                self.set_control("volume", norm);
            }
            11 => {
                self.set_control("expression", norm);
            }
            64 => {
                let down = value >= 64;
                self.sustain_pedal = down;
                if let Some(ref mut erhu) = self.erhu_engine {
                    erhu.control_change(64, value);
                }
                if let Some(ref mut flute) = self.flute_engine {
                    flute.control_change(64, value);
                }
                if !down {
                    for v in &mut self.voices {
                        if v.sustained {
                            v.sustained = false;
                        }
                    }
                }
            }
            70 => {
                self.set_control("drone_level", norm);
            }
            71 => {
                self.set_control("bend_depth", norm);
            }
            72 => {
                self.set_control("slap_tone", norm);
            }
            74 => {
                self.set_control("brightness", norm);
            }
            76 => {
                self.set_control("vibrato_rate", norm);
            }
            91 => {
                self.set_control("room", norm);
            }
            92 => {
                self.set_control("room_size", norm);
            }
            120 | 123 => self.panic(),
            _ => {}
        }
    }

    fn pitch_bend(&mut self, value_14bit: u16) {
        let norm = ((value_14bit as f64) - 8192.0) / 8192.0;
        self.pitch_bend_semi = norm.clamp(-1.0, 1.0) * self.bend_range_semi;
        if let Some(ref mut erhu) = self.erhu_engine {
            erhu.pitch_bend(value_14bit);
        }
        if let Some(ref mut flute) = self.flute_engine {
            flute.params.pitch_bend = self.pitch_bend_semi;
        }
    }

    fn set_bend_range(&mut self, semitones: f64) {
        self.bend_range_semi = semitones.clamp(1.0, 24.0);
        if let Some(ref mut erhu) = self.erhu_engine {
            erhu.set_bend_range(self.bend_range_semi);
        }
        if let Some(ref mut flute) = self.flute_engine {
            flute.set_bend_range(self.bend_range_semi);
        }
    }

    fn channel_pressure(&mut self, v: f64) {
        self.channel_pressure = v.clamp(0.0, 1.0);
        if let Some(ref mut erhu) = self.erhu_engine {
            erhu.channel_pressure(self.channel_pressure);
        }
        if let Some(ref mut flute) = self.flute_engine {
            flute.channel_pressure(self.channel_pressure);
        }
    }

    fn poly_pressure(&mut self, note: u8, v: f64) {
        let p = v.clamp(0.0, 1.0);
        if let Some(ref mut erhu) = self.erhu_engine {
            erhu.poly_pressure(note, p);
            return;
        }
        if let Some(ref mut flute) = self.flute_engine {
            flute.poly_pressure(note, p);
            return;
        }
        for voice in &mut self.voices {
            if voice.active && voice.note == note {
                voice.poly_press = p;
            }
        }
    }

    fn note_bend(&mut self, note: u8, semitones: f64) {
        let st = semitones.clamp(-48.0, 48.0);
        if let Some(ref mut erhu) = self.erhu_engine {
            erhu.note_bend(note, st);
            return;
        }
        if let Some(ref mut flute) = self.flute_engine {
            flute.note_bend(note, st);
            return;
        }
        for voice in &mut self.voices {
            if voice.active && voice.note == note {
                voice.note_bend_st = st;
            }
        }
    }

    fn note_timbre(&mut self, note: u8, v: f64) {
        let t = v.clamp(0.0, 1.0);
        if let Some(ref mut erhu) = self.erhu_engine {
            erhu.note_timbre(note, t);
            return;
        }
        if let Some(ref mut flute) = self.flute_engine {
            flute.note_timbre(note, t);
            return;
        }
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
            "expression" => self.expression = v,
            "breath_noise" => self.breath_noise = v,
            "drone_level" => self.drone_level = v,
            "vibrato_depth" => self.vibrato_depth = v,
            "vibrato_rate" => self.vibrato_rate = v,
            "portamento" => self.portamento = v,
            "bend_depth" => self.bend_depth = v,
            "slap_tone" => self.slap_tone = v,
            "brightness" => {
                self.brightness = v;
                self.filters_dirty = true;
            }
            "room" => {
                self.room = v;
                self.filters_dirty = true;
            }
            "room_size" => {
                self.room_size = v;
                self.filters_dirty = true;
            }
            "volume" => self.volume = v,
            _ => return false,
        }
        self.sync_embedded_controls();
        true
    }

    fn get_control(&self, id: &str) -> Option<f64> {
        match id {
            "expression" => Some(self.expression),
            "breath_noise" => Some(self.breath_noise),
            "drone_level" => Some(self.drone_level),
            "vibrato_depth" => Some(self.vibrato_depth),
            "vibrato_rate" => Some(self.vibrato_rate),
            "portamento" => Some(self.portamento),
            "bend_depth" => Some(self.bend_depth),
            "slap_tone" => Some(self.slap_tone),
            "brightness" => Some(self.brightness),
            "room" => Some(self.room),
            "room_size" => Some(self.room_size),
            "volume" => Some(self.volume),
            _ => None,
        }
    }

    fn set_wear(&mut self, wear: Wear) {
        self.wear = wear;
        self.filters_dirty = true;
        if let Some(ref mut erhu) = self.erhu_engine {
            erhu.set_wear(wear);
        }
        if let Some(ref mut flute) = self.flute_engine {
            flute.set_wear(wear);
        }
    }

    fn wear(&self) -> Wear {
        self.wear
    }

    fn set_tuning_hz(&mut self, a4: f64) {
        self.a4_hz = a4.clamp(380.0, 500.0);
        self.drone_tonic_hz = self.a4_hz * (-26.0_f64 / 12.0).exp2(); // G2 relative to A4
        if let Some(ref mut erhu) = self.erhu_engine {
            erhu.set_tuning_hz(self.a4_hz);
        }
        if let Some(ref mut flute) = self.flute_engine {
            flute.set_tuning_hz(self.a4_hz);
        }
    }

    fn set_micro_tuning(&mut self, cents: [f64; 12]) {
        self.micro_cents = cents;
        if let Some(ref mut erhu) = self.erhu_engine {
            PmsInstrument::set_micro_tuning(erhu.as_mut(), cents);
        }
        if let Some(ref mut flute) = self.flute_engine {
            PmsInstrument::set_micro_tuning(flute.as_mut(), cents);
        }
    }

    fn panic(&mut self) {
        if let Some(ref mut erhu) = self.erhu_engine {
            erhu.panic();
        }
        if let Some(ref mut flute) = self.flute_engine {
            flute.panic();
        }
        self.meri_env = 0.0;
        for v in &mut self.voices {
            v.clear();
        }
        self.drones.reset();
        self.body_l.reset();
        self.body_r.reset();
        self.dc_l.reset();
        self.dc_r.reset();
        self.sustain_pedal = false;
        self.has_last_note = false;
    }

    fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        self.render_stereo(out_l, out_r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_KINDS: [WorldWindKind; 6] = [
        WorldWindKind::Bagpipes,
        WorldWindKind::Shakuhachi,
        WorldWindKind::PanFlute,
        WorldWindKind::Erhu,
        WorldWindKind::Tabla,
        WorldWindKind::Djembe,
    ];

    fn rms(buf: &[f32]) -> f32 {
        (buf.iter().map(|&x| x * x).sum::<f32>() / buf.len().max(1) as f32).sqrt()
    }

    #[test]
    fn all_six_render_audible_finite_stereo_at_48k_and_96k() {
        for &fs in &[48_000.0_f64, 96_000.0_f64] {
            let n = (fs * 0.40) as usize;
            for &kind in &ALL_KINDS {
                let mut synth = WorldWindSynth::new(kind, fs);
                let note = match kind {
                    WorldWindKind::Bagpipes => 69,   // A4
                    WorldWindKind::Shakuhachi => 62, // D4
                    WorldWindKind::PanFlute => 69,   // A4
                    WorldWindKind::Erhu => 69,       // A4
                    WorldWindKind::Tabla => 60,      // C4 Dayan
                    WorldWindKind::Djembe => 55,     // G3 Open Tone
                };
                synth.note_on(note, 108);
                let mut l = vec![0.0_f32; n];
                let mut r = vec![0.0_f32; n];
                synth.render(&mut l, &mut r);

                assert!(l.iter().all(|x| x.is_finite()), "{:?} L non-finite at {} Hz", kind, fs);
                assert!(r.iter().all(|x| x.is_finite()), "{:?} R non-finite at {} Hz", kind, fs);
                let rl = rms(&l);
                let rr = rms(&r);
                assert!(
                    rl > 0.008 && rr > 0.008,
                    "{:?} too quiet at {} Hz: L={:.5} R={:.5}",
                    kind,
                    fs,
                    rl,
                    rr
                );

                // Also test low zone for Tabla (Bayan) & Djembe (Bass) and high zone (Slap)
                if kind == WorldWindKind::Tabla || kind == WorldWindKind::Djembe {
                    synth.note_on(40, 110);
                    synth.render(&mut l, &mut r);
                    assert!(rms(&l) > 0.01 && l.iter().all(|x| x.is_finite()));
                    synth.note_on(72, 110);
                    synth.render(&mut l, &mut r);
                    assert!(rms(&l) > 0.008 && l.iter().all(|x| x.is_finite()));
                }
            }
        }
    }

    #[test]
    fn pitched_instruments_are_in_tune() {
        let fs = 48_000.0_f64;
        let n = 32_768;
        let cases = [
            (WorldWindKind::Bagpipes, 69u8, 440.0_f64),
            (WorldWindKind::Shakuhachi, 69u8, 440.0_f64),
            (WorldWindKind::PanFlute, 69u8, 440.0_f64),
            (WorldWindKind::Erhu, 69u8, 440.0_f64),
        ];
        for &(kind, note, expected_hz) in &cases {
            let mut synth = WorldWindSynth::new(kind, fs);
            synth.set_control("vibrato_depth", 0.0);
            synth.set_control("bend_depth", 0.0);
            synth.set_control("drone_level", 0.0);
            synth.set_control("room", 0.0);
            synth.set_control("breath_noise", 0.05);
            synth.note_on(note, 108);

            // Skip initial 150 ms attack
            let mut warm_l = vec![0.0_f32; 7200];
            let mut warm_r = vec![0.0_f32; 7200];
            synth.render(&mut warm_l, &mut warm_r);

            let mut l = vec![0.0_f32; n];
            let mut r = vec![0.0_f32; n];
            synth.render(&mut l, &mut r);

            // Autocorrelation pitch check around expected period
            let lag_expected = (fs / expected_hz).round() as usize;
            let lag_lo = (lag_expected as f64 * 0.90) as usize;
            let lag_hi = (lag_expected as f64 * 1.10) as usize;
            let mut best_lag = lag_expected;
            let mut best_corr = f64::NEG_INFINITY;
            for lag in lag_lo..=lag_hi {
                let mut c = 0.0;
                for i in 0..(n - lag).min(8192) {
                    c += l[i] as f64 * l[i + lag] as f64;
                }
                if c > best_corr {
                    best_corr = c;
                    best_lag = lag;
                }
            }
            let est_hz = fs / best_lag as f64;
            let cents = 1200.0 * (est_hz / expected_hz).log2();
            assert!(
                cents.abs() < 25.0,
                "{:?} out of tune: est={:.2} Hz expected={:.2} Hz ({:+.1} cents)",
                kind,
                est_hz,
                expected_hz,
                cents
            );
        }
    }

    #[test]
    fn controls_round_trip_and_unknown_rejected() {
        for &kind in &ALL_KINDS {
            let mut synth = WorldWindSynth::new(kind, 48_000.0);
            for spec in synth.controls() {
                assert!(synth.set_control(spec.id, 0.73), "failed set {}", spec.id);
                let got = synth.get_control(spec.id).expect("missing get");
                assert!((got - 0.73).abs() < 1e-9, "mismatch for {}", spec.id);
            }
            assert!(!synth.set_control("nonexistent_param", 0.5));
            assert!(synth.get_control("nonexistent_param").is_none());
        }
    }

    #[test]
    fn zero_wear_is_bit_identical() {
        for &kind in &ALL_KINDS {
            let mut a = WorldWindSynth::new(kind, 48_000.0);
            let mut b = WorldWindSynth::new(kind, 48_000.0);
            b.set_wear(Wear::new(0.0, 9999));

            a.note_on(62, 105);
            b.note_on(62, 105);

            let mut la = vec![0.0_f32; 4096];
            let mut ra = vec![0.0_f32; 4096];
            let mut lb = vec![0.0_f32; 4096];
            let mut rb = vec![0.0_f32; 4096];
            a.render(&mut la, &mut ra);
            b.render(&mut lb, &mut rb);

            assert_eq!(la, lb, "{:?} L not bit-identical at wear=0", kind);
            assert_eq!(ra, rb, "{:?} R not bit-identical at wear=0", kind);
        }
    }

    #[test]
    fn mpe_per_note_methods_clean_and_finite() {
        for &kind in &ALL_KINDS {
            let mut synth = WorldWindSynth::new(kind, 48_000.0);
            synth.note_on(62, 100);
            synth.note_bend(62, 1.5);
            synth.note_timbre(62, 0.85);
            synth.poly_pressure(62, 0.7);
            let mut l = vec![0.0_f32; 4096];
            let mut r = vec![0.0_f32; 4096];
            synth.render(&mut l, &mut r);
            synth.note_off_velocity(62, 110);
            let mut tl = vec![0.0_f32; 4096];
            let mut tr = vec![0.0_f32; 4096];
            synth.render(&mut tl, &mut tr);
            assert!(
                l.iter().chain(&r).chain(&tl).chain(&tr).all(|s| s.is_finite()),
                "{:?} produced non-finite samples under MPE modulation",
                kind
            );
        }
    }
}
