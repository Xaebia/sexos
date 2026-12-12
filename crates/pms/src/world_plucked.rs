//! Clean-room, zero-dependency, CC0-calibrated World & Folk Plucked Strings
//! physical modeling engine (`WorldPluckedSynth`).
//!
//! Models eight distinct acoustic plucked-string instruments using dispersive
//! digital-waveguide (Karplus-Strong) double-course strings, velocity-dependent
//! pluck transients, curved *jawari* flat-bridge grazing nonlinearity, a
//! 13-string sympathetic *taraf* resonator bank, CC0-measured 3-band body
//! chamber formants, stereo stage ambience, and 5-domain deterministic
//! physical [`Wear`]:
//!
//! - [`WorldPluckedKind::SteelGuitar`] — Steel-String Acoustic Guitar
//!   (dreadnought body, crisp phosphor-bronze string attack, dual-polarization
//!   two-stage decay).
//! - [`WorldPluckedKind::TwelveString`] — 12-String Acoustic Guitar (octave-up
//!   double courses on bass/mid strings + unison chorus on treble courses).
//! - [`WorldPluckedKind::Banjo`] — 5-String Bluegrass Banjo (taut Remo
//!   drumhead skin bridge resonance + punchy resonator twang).
//! - [`WorldPluckedKind::Mandolin`] — Neapolitan / Bluegrass Mandolin
//!   (double-course steel unison, high string stiffness `B`, carved teardrop
//!   body, expressive tremolo).
//! - [`WorldPluckedKind::Sitar`] — Concert Sitar (curved *jawari* flat-bridge
//!   grazing nonlinearity injecting flat-rolloff buzzing harmonics + 13
//!   sympathetic *taraf* drone strings).
//! - [`WorldPluckedKind::Koto`] — Japanese 13-String Koto (silk/tetron string
//!   pluck with ivory *tsume* transient, movable *ji* bridge pitch-bend, and
//!   hollow paulownia body).
//! - [`WorldPluckedKind::Guzheng`] — Chinese 21-String Guzheng (bright
//!   steel-wound shimmering harp-zither with wide airy brilliance).
//! - [`WorldPluckedKind::Oud`] — Middle-Eastern Oud (fretless warm pear-shaped
//!   bowl-back double-course lute with *risha* attack, deep warmth, rapid HF
//!   damping, and microtonal glides).

use std::f64::consts::PI;

use crate::dsp::{Allpass1, Biquad, DcBlocker, DelayLine, OnePole, Rng, TWO_PI};
use crate::instrument::{ControlGroup, ControlSpec, PmsInstrument};
use crate::reverb::StageAmbience;
use crate::wear::{Wear, WearDomain};

const MAX_VOICES: usize = 12;
const NUM_SYMPATHETIC: usize = 13;
const CTRL_BLOCK: usize = 32;

/// The eight world & folk plucked-string instruments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorldPluckedKind {
    SteelGuitar,
    TwelveString,
    Banjo,
    Mandolin,
    Sitar,
    Koto,
    Guzheng,
    Oud,
}

impl WorldPluckedKind {
    pub fn from_name(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "steel" | "steel_guitar" | "steelguitar" | "dreadnought" | "acoustic_guitar" => {
                Self::SteelGuitar
            }
            "twelve" | "twelve_string" | "twelvestring" | "12string" | "12_string" => {
                Self::TwelveString
            }
            "banjo" | "bluegrass_banjo" | "5string_banjo" => Self::Banjo,
            "mandolin" | "neapolitan_mandolin" => Self::Mandolin,
            "sitar" | "concert_sitar" => Self::Sitar,
            "koto" | "japanese_koto" => Self::Koto,
            "guzheng" | "chinese_guzheng" | "zheng" => Self::Guzheng,
            "oud" | "arabic_oud" | "turkish_oud" => Self::Oud,
            _ => Self::SteelGuitar,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::SteelGuitar => "SteelGuitar",
            Self::TwelveString => "TwelveString",
            Self::Banjo => "Banjo",
            Self::Mandolin => "Mandolin",
            Self::Sitar => "Sitar",
            Self::Koto => "Koto",
            Self::Guzheng => "Guzheng",
            Self::Oud => "Oud",
        }
    }
}

/// Static control table for [`WorldPluckedSynth`]. Order is the NRPN index.
pub static CONTROLS: &[ControlSpec] = &[
    ControlSpec::new("pluck_pos", "Pluck Position", ControlGroup::Excitation, Some(74)),
    ControlSpec::new("pick_hardness", "Pick Hardness", ControlGroup::Excitation, Some(71)),
    ControlSpec::new("body_res", "Body Resonance", ControlGroup::Resonator, Some(21)),
    ControlSpec::new("damping", "Damping", ControlGroup::Resonator, Some(75)),
    ControlSpec::new("course_detune", "Course Detune", ControlGroup::Tuning, Some(22)),
    ControlSpec::new("jawari_buzz", "Jawari Buzz", ControlGroup::Resonator, Some(23)),
    ControlSpec::new("sympathetic", "Sympathetic", ControlGroup::Resonator, Some(24)),
    ControlSpec::new("tremolo", "Tremolo", ControlGroup::Performance, Some(1)),
    ControlSpec::new("tremolo_rate", "Tremolo Rate", ControlGroup::Performance, Some(25)),
    ControlSpec::new("pitch_glide", "Pitch Glide", ControlGroup::Performance, Some(5)),
    ControlSpec::new("brightness", "Brightness", ControlGroup::Resonator, Some(70)),
    ControlSpec::new("room", "Room", ControlGroup::Space, Some(91)),
    ControlSpec::new("room_size", "Room Size", ControlGroup::Space, Some(90)),
    ControlSpec::new("volume", "Volume", ControlGroup::Performance, Some(7)),
];

/// Normalized 0..1 control parameters for [`WorldPluckedSynth`].
#[derive(Clone, Copy, Debug)]
pub struct WorldPluckedParams {
    pub pluck_pos: f64,
    pub pick_hardness: f64,
    pub body_res: f64,
    pub damping: f64,
    pub course_detune: f64,
    pub jawari_buzz: f64,
    pub sympathetic: f64,
    pub tremolo: f64,
    pub tremolo_rate: f64,
    pub pitch_glide: f64,
    pub brightness: f64,
    pub room: f64,
    pub room_size: f64,
    pub volume: f64,
}

impl WorldPluckedParams {
    pub fn defaults_for(kind: WorldPluckedKind) -> Self {
        match kind {
            WorldPluckedKind::SteelGuitar => Self {
                pluck_pos: 0.24,
                pick_hardness: 0.56,
                body_res: 0.72,
                damping: 0.30,
                course_detune: 0.14,
                jawari_buzz: 0.0,
                sympathetic: 0.14,
                tremolo: 0.0,
                tremolo_rate: 0.45,
                pitch_glide: 0.04,
                brightness: 0.52,
                room: 0.24,
                room_size: 0.48,
                volume: 0.80,
            },
            WorldPluckedKind::TwelveString => Self {
                pluck_pos: 0.22,
                pick_hardness: 0.62,
                body_res: 0.76,
                damping: 0.22,
                course_detune: 0.52,
                jawari_buzz: 0.0,
                sympathetic: 0.24,
                tremolo: 0.0,
                tremolo_rate: 0.45,
                pitch_glide: 0.04,
                brightness: 0.60,
                room: 0.30,
                room_size: 0.55,
                volume: 0.80,
            },
            WorldPluckedKind::Banjo => Self {
                pluck_pos: 0.18,
                pick_hardness: 0.78,
                body_res: 0.84,
                damping: 0.46,
                course_detune: 0.12,
                jawari_buzz: 0.06,
                sympathetic: 0.12,
                tremolo: 0.0,
                tremolo_rate: 0.55,
                pitch_glide: 0.08,
                brightness: 0.66,
                room: 0.22,
                room_size: 0.42,
                volume: 0.80,
            },
            WorldPluckedKind::Mandolin => Self {
                pluck_pos: 0.20,
                pick_hardness: 0.74,
                body_res: 0.78,
                damping: 0.40,
                course_detune: 0.48,
                jawari_buzz: 0.0,
                sympathetic: 0.16,
                tremolo: 0.18,
                tremolo_rate: 0.62,
                pitch_glide: 0.04,
                brightness: 0.64,
                room: 0.26,
                room_size: 0.46,
                volume: 0.80,
            },
            WorldPluckedKind::Sitar => Self {
                pluck_pos: 0.16,
                pick_hardness: 0.70,
                body_res: 0.80,
                damping: 0.18,
                course_detune: 0.20,
                jawari_buzz: 0.78,
                sympathetic: 0.76,
                tremolo: 0.0,
                tremolo_rate: 0.40,
                pitch_glide: 0.36,
                brightness: 0.76,
                room: 0.36,
                room_size: 0.62,
                volume: 0.80,
            },
            WorldPluckedKind::Koto => Self {
                pluck_pos: 0.26,
                pick_hardness: 0.60,
                body_res: 0.76,
                damping: 0.26,
                course_detune: 0.16,
                jawari_buzz: 0.08,
                sympathetic: 0.30,
                tremolo: 0.0,
                tremolo_rate: 0.45,
                pitch_glide: 0.28,
                brightness: 0.56,
                room: 0.34,
                room_size: 0.58,
                volume: 0.80,
            },
            WorldPluckedKind::Guzheng => Self {
                pluck_pos: 0.22,
                pick_hardness: 0.68,
                body_res: 0.78,
                damping: 0.20,
                course_detune: 0.18,
                jawari_buzz: 0.04,
                sympathetic: 0.44,
                tremolo: 0.0,
                tremolo_rate: 0.68,
                pitch_glide: 0.22,
                brightness: 0.70,
                room: 0.38,
                room_size: 0.64,
                volume: 0.80,
            },
            WorldPluckedKind::Oud => Self {
                pluck_pos: 0.30,
                pick_hardness: 0.42,
                body_res: 0.82,
                damping: 0.56,
                course_detune: 0.42,
                jawari_buzz: 0.0,
                sympathetic: 0.18,
                tremolo: 0.0,
                tremolo_rate: 0.50,
                pitch_glide: 0.42,
                brightness: 0.26,
                room: 0.28,
                room_size: 0.50,
                volume: 0.80,
            },
        }
    }
}

/// CC0-calibrated acoustic specification for each instrument.
#[derive(Clone, Copy)]
struct InstrumentSpec {
    /// Measured 3-band body chamber formants: (freq_hz, gain_db, q).
    formants: [(f64, f64, f64); 3],
    /// Spectral tilt high-shelf: (freq_hz, gain_db) for Studio EQ calibration.
    tilt_hz: f64,
    tilt_db: f64,
    /// Low-cut highpass frequency to keep sub-band clean.
    hp_hz: f64,
    /// String stiffness dispersion coefficient `a` for 2-stage Allpass1 (from measured B).
    dispersion_a: f64,
    /// Base low-frequency decay T60 (seconds) at C4.
    t60_low: f64,
    /// Base loop lowpass cutoff (Hz) controlling high-frequency decay T60_hi.
    loop_lp_hz: f64,
    /// Attack transient burst duration (seconds, 0..40ms) and relative level.
    attack_ms: f64,
    attack_gain: f64,
    /// Bridge/body knock transient level & resonance Hz.
    knock_gain: f64,
    knock_hz: f64,
    /// Secondary string mix (0..1) and whether it's a double-course or 12-string octave.
    sec_mix: f64,
    octave_below_note: Option<u8>,
    /// Secondary pick stagger delay in ms (for double-course / 12-string shimmer).
    sec_stagger_ms: f64,
    /// Base secondary detune in cents at `course_detune = 0.5`.
    base_detune_cents: f64,
    /// Velocity-driven initial pitch-stretch in cents (sharp attack settling to f0).
    pitch_stretch_cents: f64,
    /// Release damping multiplier on note-off (lower = faster damping; near 1.0 = harp/zither ring).
    release_damp: f64,
    /// Output normalization gain.
    output_gain: f64,
}

fn spec_for(kind: WorldPluckedKind) -> InstrumentSpec {
    match kind {
        // Measured CC0 SteelGuitar: f1=328Hz, f2=785Hz, f3=2216Hz, B=0.000159, T60_lo=5.41s, T60_hi=0.86s
        WorldPluckedKind::SteelGuitar => InstrumentSpec {
            formants: [(328.0, 4.2, 2.2), (785.0, 3.0, 2.8), (2216.0, 4.5, 2.8)],
            tilt_hz: 2800.0,
            tilt_db: 1.5,
            hp_hz: 60.0,
            dispersion_a: -0.14,
            t60_low: 5.2,
            loop_lp_hz: 9200.0,
            attack_ms: 16.0,
            attack_gain: 0.42,
            knock_gain: 0.34,
            knock_hz: 155.0,
            sec_mix: 0.32,
            octave_below_note: None,
            sec_stagger_ms: 0.15,
            base_detune_cents: 1.4,
            pitch_stretch_cents: 6.0,
            release_damp: 0.992,
            output_gain: 1.06,
        },
        // Measured CC0 TwelveString: f1=328Hz, f2=582Hz, f3=2450Hz, B=0.000399, lush long sustain
        WorldPluckedKind::TwelveString => InstrumentSpec {
            formants: [(328.0, 5.2, 2.0), (582.0, 3.8, 2.6), (2450.0, 5.4, 2.6)],
            tilt_hz: 3000.0,
            tilt_db: 3.5,
            hp_hz: 52.0,
            dispersion_a: -0.22,
            t60_low: 6.4,
            loop_lp_hz: 12500.0,
            attack_ms: 18.0,
            attack_gain: 0.38,
            knock_gain: 0.32,
            knock_hz: 140.0,
            sec_mix: 0.82,
            octave_below_note: Some(58), // E2..A#3 have octave-up companion; B3+ unison shimmer
            sec_stagger_ms: 1.8,
            base_detune_cents: 6.5,
            pitch_stretch_cents: 5.0,
            release_damp: 0.994,
            output_gain: 0.67,
        },
        // Measured CC0 Banjo: f1=311Hz, f2=699Hz (Remo head), f3=2497Hz (twang), B=0.000491, rolloff=-4.5dB/oct
        WorldPluckedKind::Banjo => InstrumentSpec {
            formants: [(311.0, 4.4, 2.4), (699.0, 6.8, 3.0), (2497.0, 6.4, 3.0)],
            tilt_hz: 3200.0,
            tilt_db: 2.0,
            hp_hz: 85.0,
            dispersion_a: -0.26,
            t60_low: 2.3,
            loop_lp_hz: 10500.0,
            attack_ms: 11.0,
            attack_gain: 0.52,
            knock_gain: 0.52,
            knock_hz: 165.0, // Drumhead pot/air thump
            sec_mix: 0.25,
            octave_below_note: None,
            sec_stagger_ms: 0.1,
            base_detune_cents: 1.2,
            pitch_stretch_cents: 16.0,
            release_damp: 0.988,
            output_gain: 0.74,
        },
        // Measured CC0 Mandolin: f1=292Hz, f2=1176Hz (carved top), f3=1982Hz, B=0.000814, rolloff=-1.9dB/oct
        WorldPluckedKind::Mandolin => InstrumentSpec {
            formants: [(292.0, 4.8, 2.4), (1176.0, 5.0, 3.0), (1982.0, 5.2, 3.0)],
            tilt_hz: 3000.0,
            tilt_db: 1.0,
            hp_hz: 110.0,
            dispersion_a: -0.34,
            t60_low: 2.6,
            loop_lp_hz: 9600.0,
            attack_ms: 10.0,
            attack_gain: 0.46,
            knock_gain: 0.30,
            knock_hz: 240.0,
            sec_mix: 0.86,
            octave_below_note: None,
            sec_stagger_ms: 1.1,
            base_detune_cents: 5.5,
            pitch_stretch_cents: 10.0,
            release_damp: 0.990,
            output_gain: 0.72,
        },
        // Measured CC0 Sitar: f1=339Hz, f2=523Hz, f3=2112Hz (jawari), B=0.000229, rolloff=-0.72dB/oct!
        WorldPluckedKind::Sitar => InstrumentSpec {
            formants: [(339.0, 4.2, 2.4), (523.0, 5.4, 2.8), (2112.0, 7.8, 3.0)],
            tilt_hz: 3200.0,
            tilt_db: -2.0,
            hp_hz: 80.0,
            dispersion_a: -0.18,
            t60_low: 6.2,
            loop_lp_hz: 7800.0,
            attack_ms: 18.0,
            attack_gain: 0.30,
            knock_gain: 0.18,
            knock_hz: 175.0,
            sec_mix: 0.35,
            octave_below_note: None,
            sec_stagger_ms: 0.4,
            base_detune_cents: 3.0,
            pitch_stretch_cents: 14.0,
            release_damp: 0.997, // Sitar strings ring freely into sympathetic taraf
            output_gain: 0.20,
        },
        // Measured CC0 Koto: f1=320Hz (paulownia), f2=793Hz, f3=2150Hz, B=0.000216, T60_lo=5.58s
        WorldPluckedKind::Koto => InstrumentSpec {
            formants: [(320.0, 5.4, 2.3), (793.0, 4.4, 2.8), (2150.0, 5.6, 2.8)],
            tilt_hz: 2600.0,
            tilt_db: 2.5,
            hp_hz: 70.0,
            dispersion_a: -0.17,
            t60_low: 5.5,
            loop_lp_hz: 11200.0,
            attack_ms: 16.0,
            attack_gain: 0.44,
            knock_gain: 0.30,
            knock_hz: 160.0,
            sec_mix: 0.28,
            octave_below_note: None,
            sec_stagger_ms: 0.25,
            base_detune_cents: 1.8,
            pitch_stretch_cents: 24.0, // Expressive movable ji-bridge tension bend!
            release_damp: 0.996,
            output_gain: 0.71,
        },
        // Measured CC0 Guzheng: f1=260Hz, f2=653Hz, f3=1969Hz, B=0.000100, shimmering brilliance
        WorldPluckedKind::Guzheng => InstrumentSpec {
            formants: [(260.0, 5.0, 2.2), (653.0, 4.2, 2.8), (1969.0, 6.2, 2.8)],
            tilt_hz: 3000.0,
            tilt_db: 4.2,
            hp_hz: 65.0,
            dispersion_a: -0.11,
            t60_low: 6.0,
            loop_lp_hz: 14000.0,
            attack_ms: 14.0,
            attack_gain: 0.42,
            knock_gain: 0.34,
            knock_hz: 145.0,
            sec_mix: 0.34,
            octave_below_note: None,
            sec_stagger_ms: 0.2,
            base_detune_cents: 2.0,
            pitch_stretch_cents: 18.0,
            release_damp: 0.997,
            output_gain: 0.74,
        },
        // Measured CC0 Oud: f1=331Hz (bowl), f2=598Hz (cedar), f3=1988Hz, B=0.000079, T60_lo=4.88s, T60_hi=0.27s
        WorldPluckedKind::Oud => InstrumentSpec {
            formants: [(331.0, 6.2, 2.0), (598.0, 6.8, 2.4), (1988.0, -1.5, 2.2)],
            tilt_hz: 1400.0,
            tilt_db: -8.5,
            hp_hz: 58.0,
            dispersion_a: -0.08,
            t60_low: 4.4,
            loop_lp_hz: 2400.0, // Rapid warm nylon/gut HF damping!
            attack_ms: 12.0,
            attack_gain: 0.44, // Crisp risha plectrum attack
            knock_gain: 0.36,
            knock_hz: 135.0,
            sec_mix: 0.84,
            octave_below_note: None,
            sec_stagger_ms: 1.3,
            base_detune_cents: 4.8,
            pitch_stretch_cents: 8.0,
            release_damp: 0.990,
            output_gain: 1.80,
        },
    }
}

/// One dispersive digital-waveguide string loop.
struct WaveguideString {
    delay: DelayLine,
    lp: OnePole,
    disp1: Allpass1,
    disp2: Allpass1,
    dc: DcBlocker,
    comb_delay: DelayLine,
    pluck_lp: OnePole,
    /// Current loop delay in samples.
    loop_delay: f64,
    /// Scalar per-round-trip feedback gain.
    loop_gain: f64,
    /// Running RMS energy estimate for amplitude-dependent jawari grazing.
    env: f64,
}

impl WaveguideString {
    fn new(fs: f64) -> Self {
        // Support down to ~28 Hz at 96 kHz
        let max_len = (fs / 25.0) as usize + 32;
        Self {
            delay: DelayLine::new(max_len),
            lp: OnePole::new(),
            disp1: Allpass1::new(0.0),
            disp2: Allpass1::new(0.0),
            dc: DcBlocker::new(fs, 18.0),
            comb_delay: DelayLine::new(max_len / 2 + 16),
            pluck_lp: OnePole::new(),
            loop_delay: 100.0,
            loop_gain: 0.996,
            env: 0.0,
        }
    }

    fn reset(&mut self) {
        self.delay.clear();
        self.lp.reset();
        self.disp1.reset();
        self.disp2.reset();
        self.dc.reset();
        self.comb_delay.clear();
        self.pluck_lp.reset();
        self.env = 0.0;
    }

    fn configure(
        &mut self,
        fs: f64,
        f0: f64,
        t60: f64,
        lp_hz: f64,
        disp_a: f64,
        pick_lp_hz: f64,
    ) {
        let f0 = f0.clamp(28.0, fs * 0.22);
        self.lp.set_cutoff(fs, lp_hz.clamp(220.0, fs * 0.45));
        self.disp1.set_coeff(disp_a);
        self.disp2.set_coeff(disp_a * 0.75);
        self.pluck_lp.set_cutoff(fs, pick_lp_hz.clamp(350.0, fs * 0.45));

        let period = fs / f0;
        let phase_d = self.lp.phase_delay(fs, f0)
            + self.disp1.phase_delay(fs, f0)
            + self.disp2.phase_delay(fs, f0);
        self.loop_delay = (period - phase_d).max(2.0);

        // Compute round-trip gain g such that g^(f0 * t60) = 10^(-3) = 0.001
        let cycles = (f0 * t60.max(0.08)).max(1.0);
        self.loop_gain = (-6.907755278982137 / cycles).exp().clamp(0.85, 0.99965);
    }

    #[inline]
    fn tick(
        &mut self,
        exc: f64,
        comb_samples: f64,
        release_mult: f64,
        jawari: f64,
        buzz_fault: f64,
    ) -> f64 {
        // Pluck-position comb filter shapes excitation spectrum (sin(k * pi * beta))
        let shaped_exc = self.pluck_lp.process(exc);
        self.comb_delay.write(shaped_exc);
        let c_exc = shaped_exc - 0.85 * self.comb_delay.read_linear(comb_samples.max(1.0));

        // Read waveguide loop
        let raw = self.delay.read_cubic(self.loop_delay);
        let filt = self.lp.process(raw);
        let disp = self.disp2.process(self.disp1.process(filt));
        let clean = self.dc.process(disp);

        // Track amplitude envelope for physical grazing nonlinearity
        self.env = 0.996 * self.env + 0.004 * clean.abs();

        // Curved jawari flat-bridge grazing nonlinearity (asymmetric barrier + harmonic edge)
        let mut loop_sig = clean;
        if jawari > 1e-4 {
            let thresh = 0.028 * (1.0 - 0.55 * jawari);
            if loop_sig > thresh {
                let over = loop_sig - thresh;
                // Gentle grazing compression + crisp upper-harmonic edge
                loop_sig -= jawari * 0.38 * over / (1.0 + 4.5 * over);
            }
            // Subtle amplitude-dependent harmonic injection
            let buzz_edge = (loop_sig * (1.0 + 5.5 * jawari)).tanh() - loop_sig;
            loop_sig += jawari * 0.14 * buzz_edge;
        }
        if buzz_fault > 1e-4 {
            // Localized worn fret buzz rattle on large excursions
            if loop_sig.abs() > 0.08 {
                let sgn = loop_sig.signum();
                loop_sig -= sgn * buzz_fault * 0.035 * (loop_sig.abs() - 0.08);
            }
        }

        let fb = (self.loop_gain * release_mult).clamp(0.0, 0.9997);
        let next = (loop_sig * fb + c_exc).clamp(-2.5, 2.5);
        self.delay.write(next);

        // Bridge output carries bright curved-jawari grazing harmonics on Sitar
        if jawari > 1e-4 {
            // Sharp asymmetric flat-bridge contact kink (rich 3rd..18th harmonics)
            let drive = clean * (5.0 + 14.0 * jawari);
            let kink = (drive.max(0.0).tanh() - clean * 1.1)
                + 0.48 * (drive * 3.4).sin() * clean.abs();
            clean + jawari * 0.72 * kink
        } else {
            clean
        }
    }
}

/// One polyphonic plucked-string voice (coupled primary + secondary waveguides).
struct Voice {
    active: bool,
    held: bool,
    note: u8,
    velocity: f64,
    age: u64,
    base_f0: f64,
    cur_f0: f64,
    target_f0: f64,
    glide_coeff: f64,
    pitch_stretch_st: f64,
    pitch_stretch_decay: f64,
    note_bend_st: f64,
    note_timbre: f64,
    poly_press: f64,
    release_vel: f64,
    /// Attack excitation countdown in samples.
    exc_rem: usize,
    exc_total: usize,
    /// Stagger countdown before secondary string is plucked.
    sec_delay_rem: usize,
    sec_exc_rem: usize,
    /// Bridge/body knock resonator state.
    knock_bp: Biquad,
    knock_imp: f64,
    /// Stereo pan derived from note position.
    pan_l: f64,
    pan_r: f64,
    /// Tremolo re-pluck phase for Mandolin / Guzheng / Oud.
    trem_phase: f64,
    /// Localized wear fault severity for this note.
    wear_loss_mult: f64,
    wear_buzz: f64,
    wear_detune_cents: f64,
    wear_exc_scale: f64,
    /// Coupled strings.
    primary: WaveguideString,
    secondary: WaveguideString,
    /// Silence counter for automatic voice deactivation.
    quiet_samples: usize,
}

impl Voice {
    fn new(fs: f64) -> Self {
        Self {
            active: false,
            held: false,
            note: 60,
            velocity: 0.8,
            age: 0,
            base_f0: 261.63,
            cur_f0: 261.63,
            target_f0: 261.63,
            glide_coeff: 1.0,
            pitch_stretch_st: 0.0,
            pitch_stretch_decay: 0.995,
            note_bend_st: 0.0,
            note_timbre: 0.5,
            poly_press: 0.0,
            release_vel: 0.5,
            exc_rem: 0,
            exc_total: 1,
            sec_delay_rem: 0,
            sec_exc_rem: 0,
            knock_bp: Biquad::bandpass_peak(fs, 300.0, 3.0),
            knock_imp: 0.0,
            pan_l: 0.707,
            pan_r: 0.707,
            trem_phase: 0.0,
            wear_loss_mult: 1.0,
            wear_buzz: 0.0,
            wear_detune_cents: 0.0,
            wear_exc_scale: 1.0,
            primary: WaveguideString::new(fs),
            secondary: WaveguideString::new(fs),
            quiet_samples: 0,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.held = false;
        self.exc_rem = 0;
        self.sec_exc_rem = 0;
        self.knock_imp = 0.0;
        self.knock_bp.reset();
        self.primary.reset();
        self.secondary.reset();
        self.quiet_samples = 0;
    }
}

/// 13-string sympathetic *taraf* / open-string resonator bank.
struct SympatheticBank {
    delays: [DelayLine; NUM_SYMPATHETIC],
    lps: [OnePole; NUM_SYMPATHETIC],
    period: [f64; NUM_SYMPATHETIC],
    gain: [f64; NUM_SYMPATHETIC],
}

// 13-string Sitar Taraf / open-string scale (semitones above C3 = MIDI 48)
const SYMP_SEMITONES: [i32; NUM_SYMPATHETIC] = [0, 2, 4, 5, 7, 9, 11, 12, 14, 16, 17, 19, 24];

impl SympatheticBank {
    fn new(fs: f64) -> Self {
        let max_len = (fs / 60.0) as usize + 32;
        let delays = std::array::from_fn(|_| DelayLine::new(max_len));
        let lps = [OnePole::new(); NUM_SYMPATHETIC];
        let mut bank = Self {
            delays,
            lps,
            period: [200.0; NUM_SYMPATHETIC],
            gain: [0.996; NUM_SYMPATHETIC],
        };
        bank.retune(fs, 440.0, &[0.0; 12], WorldPluckedKind::Sitar);
        bank
    }

    fn retune(&mut self, fs: f64, a4_hz: f64, micro_cents: &[f64; 12], kind: WorldPluckedKind) {
        let root_midi = match kind {
            WorldPluckedKind::Sitar => 48, // C3..C5 classic 13 taraf strings
            WorldPluckedKind::Guzheng | WorldPluckedKind::Koto => 50, // D3..D5
            WorldPluckedKind::Mandolin => 55, // G3..G5
            _ => 40, // E2..E4 guitar/oud open-string sympathetics
        };
        let (lp_hz, base_g): (f64, f64) = match kind {
            WorldPluckedKind::Sitar => (5200.0, 0.9978),
            WorldPluckedKind::Guzheng => (4600.0, 0.9968),
            WorldPluckedKind::Koto => (3600.0, 0.9962),
            WorldPluckedKind::Oud => (1900.0, 0.9940),
            _ => (3400.0, 0.9955),
        };
        for i in 0..NUM_SYMPATHETIC {
            let midi = root_midi + SYMP_SEMITONES[i];
            let pc = (midi.rem_euclid(12)) as usize;
            let f = a4_hz * ((midi as f64 - 69.0 + micro_cents[pc] / 100.0) / 12.0).exp2();
            self.lps[i].set_cutoff(fs, lp_hz.min(fs * 0.42));
            let pd = self.lps[i].phase_delay(fs, f);
            self.period[i] = (fs / f - pd).max(4.0);
            self.gain[i] = base_g;
        }
    }

    fn clear(&mut self) {
        for i in 0..NUM_SYMPATHETIC {
            self.delays[i].clear();
            self.lps[i].reset();
        }
    }

    #[inline]
    fn process(&mut self, bridge_in: f64, amount: f64) -> (f64, f64) {
        if amount <= 1e-4 {
            return (0.0, 0.0);
        }
        let drive = bridge_in * 0.042;
        let mut sum_l = 0.0;
        let mut sum_r = 0.0;
        for i in 0..NUM_SYMPATHETIC {
            let r = self.delays[i].read_linear(self.period[i]);
            let y = self.lps[i].process(r) * self.gain[i];
            self.delays[i].write((y + drive).clamp(-1.5, 1.5));
            if i % 2 == 0 {
                sum_l += y;
            } else {
                sum_r += y;
            }
        }
        let scale = amount * 0.24;
        (sum_l * scale, sum_r * scale)
    }
}

/// Pure-Rust World & Folk Plucked Strings physical modeling synthesizer.
pub struct WorldPluckedSynth {
    kind: WorldPluckedKind,
    fs: f64,
    params: WorldPluckedParams,
    spec: InstrumentSpec,
    voices: Vec<Voice>,
    sympathetic: SympatheticBank,
    /// 3-band stereo body chamber formants + tilt shelf + low-cut HP.
    body_l: [Biquad; 3],
    body_r: [Biquad; 3],
    tilt_l: Biquad,
    tilt_r: Biquad,
    hp_l: Biquad,
    hp_r: Biquad,
    reverb: StageAmbience,
    dc_l: DcBlocker,
    dc_r: DcBlocker,
    rng: Rng,
    wear: Wear,
    a4_hz: f64,
    micro_cents: [f64; 12],
    pitch_bend_st: f64,
    bend_range_st: f64,
    channel_press: f64,
    sustain_pedal: bool,
    last_f0: Option<f64>,
    note_counter: u64,
    ctrl_countdown: usize,
}

impl WorldPluckedSynth {
    pub fn new(kind: WorldPluckedKind, fs: f64, seed: u64) -> Self {
        let fs = fs.max(8_000.0);
        let params = WorldPluckedParams::defaults_for(kind);
        let spec = spec_for(kind);
        let voices = (0..MAX_VOICES).map(|_| Voice::new(fs)).collect();
        let mut sympathetic = SympatheticBank::new(fs);
        sympathetic.retune(fs, 440.0, &[0.0; 12], kind);

        let mut reverb = StageAmbience::new(fs);
        reverb.amount = params.room;
        reverb.room_size = 0.35 + params.room_size * 1.10;
        reverb.damping = 0.45;
        reverb.update();

        let mut s = Self {
            kind,
            fs,
            params,
            spec,
            voices,
            sympathetic,
            body_l: [Biquad::bypass(); 3],
            body_r: [Biquad::bypass(); 3],
            tilt_l: Biquad::bypass(),
            tilt_r: Biquad::bypass(),
            hp_l: Biquad::highpass(fs, spec.hp_hz, 0.707),
            hp_r: Biquad::highpass(fs, spec.hp_hz, 0.707),
            reverb,
            dc_l: DcBlocker::new(fs, 16.0),
            dc_r: DcBlocker::new(fs, 16.0),
            rng: Rng::new(seed ^ 0x574F_524C_4450_4C4B),
            wear: Wear::default(),
            a4_hz: 440.0,
            micro_cents: [0.0; 12],
            pitch_bend_st: 0.0,
            bend_range_st: 2.0,
            channel_press: 0.0,
            sustain_pedal: false,
            last_f0: None,
            note_counter: 0,
            ctrl_countdown: 0,
        };
        s.update_body_filters();
        s
    }

    pub fn kind(&self) -> WorldPluckedKind {
        self.kind
    }

    pub fn params(&self) -> WorldPluckedParams {
        self.params
    }

    fn note_to_hz(&self, note: u8) -> f64 {
        let pc = (note % 12) as usize;
        self.a4_hz * ((note as f64 - 69.0 + self.micro_cents[pc] / 100.0) / 12.0).exp2()
    }

    fn update_body_filters(&mut self) {
        let res_scale = 0.25 + 1.15 * self.params.body_res;
        let struct_wear = if self.wear.is_mint() {
            0.0
        } else {
            self.wear.level(WearDomain::Structure)
        };

        for i in 0..3 {
            let (base_f, base_db, base_q) = self.spec.formants[i];
            let f_shift = if struct_wear > 0.0 {
                1.0 + 0.07 * struct_wear * self.wear.part(i as u32, 0xB0D1)
            } else {
                1.0
            };
            let q_scale = if struct_wear > 0.0 {
                1.0 - 0.25 * struct_wear
            } else {
                1.0
            };
            let f_l = (base_f * f_shift * 0.985).clamp(40.0, self.fs * 0.44);
            let f_r = (base_f * f_shift * 1.015).clamp(40.0, self.fs * 0.44);
            let q = (base_q * q_scale).clamp(0.5, 16.0);
            let db = (base_db * res_scale).clamp(-18.0, 14.0);
            self.body_l[i].set_coeffs_from(Biquad::peaking(self.fs, f_l, q, db));
            self.body_r[i].set_coeffs_from(Biquad::peaking(self.fs, f_r, q, db));
        }

        // Brightness control trims the high-shelf tilt around calibrated baseline
        let bright_trim = (self.params.brightness - 0.5) * 10.0;
        let tilt_db = (self.spec.tilt_db + bright_trim).clamp(-18.0, 10.0);
        let tilt = Biquad::high_shelf(self.fs, self.spec.tilt_hz, 0.75, tilt_db);
        self.tilt_l.set_coeffs_from(tilt);
        self.tilt_r.set_coeffs_from(tilt);
    }

    fn update_reverb(&mut self) {
        self.reverb.amount = self.params.room.clamp(0.0, 1.0);
        self.reverb.room_size = 0.35 + self.params.room_size.clamp(0.0, 1.0) * 1.10;
        self.reverb.update();
    }

    fn alloc_voice(&mut self, note: u8) -> usize {
        // 1. Reuse inactive voice
        if let Some(i) = self.voices.iter().position(|v| !v.active) {
            return i;
        }
        // 2. Reuse same note
        if let Some(i) = self.voices.iter().position(|v| v.note == note) {
            return i;
        }
        // 3. Steal oldest released voice, else oldest active voice
        self.voices
            .iter()
            .enumerate()
            .min_by_key(|(_, v)| (v.held, v.age))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn configure_voice_strings(
        fs: f64,
        spec: InstrumentSpec,
        params: WorldPluckedParams,
        global_pitch_ratio: f64,
        v: &mut Voice,
    ) {
        let stretch_ratio = (v.pitch_stretch_st / 12.0).exp2();
        let bend_ratio = (v.note_bend_st / 12.0).exp2();
        let wear_ratio = (v.wear_detune_cents / 1200.0).exp2();
        let f1 = (v.cur_f0 * global_pitch_ratio * stretch_ratio * bend_ratio * wear_ratio)
            .clamp(28.0, fs * 0.22);

        // Secondary string: octave-up on 12-string bass/mid courses, else unison + detune
        let is_octave = spec
            .octave_below_note
            .map(|thr| v.note <= thr)
            .unwrap_or(false);
        let detune_cents = spec.base_detune_cents * (0.25 + 1.5 * params.course_detune);
        let f2_base = if is_octave { f1 * 2.0 } else { f1 };
        let f2 = (f2_base * (detune_cents / 1200.0).exp2()).clamp(28.0, fs * 0.24);

        // Register-scaled T60 & loop LP cutoff
        let reg = (261.63 / f1.max(40.0)).powf(0.45).clamp(0.45, 2.2);
        let damp_scale = (1.35 - 0.95 * params.damping).clamp(0.25, 1.5);
        let t60_1 = (spec.t60_low * reg * damp_scale * v.wear_loss_mult).max(0.18);
        let t60_2 = t60_1 * if is_octave { 0.88 } else { 1.12 };

        let bright_scale = 0.45 + 1.15 * params.brightness + 0.35 * (v.note_timbre - 0.5);
        let lp1 = (spec.loop_lp_hz * bright_scale * (0.7 + 0.55 * v.velocity) * v.wear_loss_mult)
            .clamp(380.0, fs * 0.44);
        let lp2 = (lp1 * if is_octave { 1.15 } else { 0.94 }).clamp(380.0, fs * 0.44);

        let pick_lp = (700.0 + 9500.0 * params.pick_hardness * (0.55 + 0.65 * v.velocity))
            .clamp(450.0, fs * 0.44);

        v.primary
            .configure(fs, f1, t60_1, lp1, spec.dispersion_a, pick_lp);
        v.secondary.configure(
            fs,
            f2,
            t60_2,
            lp2,
            spec.dispersion_a * 0.92,
            pick_lp * 1.05,
        );
    }
}

impl PmsInstrument for WorldPluckedSynth {
    fn note_on(&mut self, note: u8, velocity: u8) {
        if velocity == 0 {
            self.note_off(note);
            return;
        }
        let vel = (velocity as f64 / 127.0).clamp(0.05, 1.0);
        let idx = self.alloc_voice(note);
        self.note_counter = self.note_counter.wrapping_add(1);
        let target_f0 = self.note_to_hz(note);

        // Compute glide starting pitch when pitch_glide > 0 and previous note exists
        let start_f0 = if self.params.pitch_glide > 0.08 {
            if let Some(prev) = self.last_f0 {
                let ratio = (target_f0 / prev).clamp(0.5, 2.0);
                // Blend partway from previous pitch for musical fretless/meend slide
                target_f0 / ratio.powf(0.35 * self.params.pitch_glide)
            } else {
                target_f0
            }
        } else {
            target_f0
        };
        self.last_f0 = Some(target_f0);

        let glide_tau = 0.008 + 0.14 * self.params.pitch_glide * self.params.pitch_glide;
        let glide_coeff = 1.0 - (-(CTRL_BLOCK as f64) / (glide_tau * self.fs)).exp();

        // Compute deterministic per-note physical wear (strictly 0 / 1 when mint)
        let (wear_detune, wear_loss, wear_buzz, wear_exc) = if self.wear.is_mint() {
            (0.0, 1.0, 0.0, 1.0)
        } else {
            let p = note as u32;
            let tun = self.wear.level(WearDomain::Tuning);
            let exc = self.wear.level(WearDomain::Exciter);
            let loss = self.wear.level(WearDomain::Loss);
            let noi = self.wear.level(WearDomain::Noise);

            let det = tun * 18.0 * self.wear.part_gauss(p, 0x101);
            let dead_fret = self.wear.fault(p, 0x202, WearDomain::Loss, 0.12);
            let l_mult = (1.0 - 0.35 * loss - 0.45 * dead_fret).clamp(0.22, 1.0);
            let bz = noi * 0.45 + self.wear.fault(p, 0x303, WearDomain::Noise, 0.18) * 0.85;
            let ex = (1.0 - 0.30 * exc * (0.5 + 0.5 * self.wear.part(p, 0x404))).clamp(0.5, 1.0);
            (det, l_mult, bz, ex)
        };

        let exc_len = ((self.spec.attack_ms * 0.001 * self.fs) as usize).max(16);
        let stagger = ((self.spec.sec_stagger_ms * 0.001 * self.fs) as usize).max(0);
        let pan = ((note as f64 - 60.0) / 36.0).clamp(-0.65, 0.65);
        let pan_ang = (pan + 1.0) * 0.25 * PI;

        let spec = self.spec;
        let fs = self.fs;
        let params = self.params;
        let global_pitch_ratio = (self.pitch_bend_st / 12.0).exp2();

        let v = &mut self.voices[idx];
        v.reset();
        v.active = true;
        v.held = true;
        v.note = note;
        v.velocity = vel;
        v.age = self.note_counter;
        v.base_f0 = target_f0;
        v.cur_f0 = start_f0;
        v.target_f0 = target_f0;
        v.glide_coeff = glide_coeff;
        v.pitch_stretch_st = (spec.pitch_stretch_cents * vel * vel) / 100.0;
        v.pitch_stretch_decay = (-(CTRL_BLOCK as f64) / (0.045 * fs)).exp();
        v.note_bend_st = 0.0;
        v.note_timbre = 0.5;
        v.poly_press = 0.0;
        v.release_vel = 0.5;
        v.exc_rem = exc_len;
        v.exc_total = exc_len;
        v.sec_delay_rem = stagger;
        v.sec_exc_rem = exc_len;
        v.knock_bp = Biquad::bandpass_peak(fs, spec.knock_hz, 3.2);
        v.knock_imp = spec.knock_gain * vel * wear_exc;
        v.pan_l = pan_ang.cos() * 1.41421356;
        v.pan_r = pan_ang.sin() * 1.41421356;
        v.trem_phase = 0.0;
        v.wear_loss_mult = wear_loss;
        v.wear_buzz = wear_buzz;
        v.wear_detune_cents = wear_detune;
        v.wear_exc_scale = wear_exc;

        Self::configure_voice_strings(fs, spec, params, global_pitch_ratio, v);
    }

    fn note_off(&mut self, note: u8) {
        self.note_off_velocity(note, 64);
    }

    fn note_off_velocity(&mut self, note: u8, velocity: u8) {
        let rel_vel = (velocity as f64 / 127.0).clamp(0.0, 1.0);
        for v in &mut self.voices {
            if v.active && v.note == note && v.held {
                v.held = false;
                v.release_vel = rel_vel;
            }
        }
    }

    fn control_change(&mut self, cc: u8, value: u8) {
        let norm = (value as f64 / 127.0).clamp(0.0, 1.0);
        match cc {
            64 => self.sustain_pedal = value >= 64,
            120 | 123 => self.panic(),
            _ => {
                for spec in CONTROLS {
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
        self.pitch_bend_st = norm.clamp(-1.0, 1.0) * self.bend_range_st;
    }

    fn set_bend_range(&mut self, semitones: f64) {
        self.bend_range_st = semitones.clamp(0.5, 24.0);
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
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.note_bend_st = semitones.clamp(-24.0, 24.0);
            }
        }
    }

    fn note_timbre(&mut self, note: u8, val: f64) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.note_timbre = val.clamp(0.0, 1.0);
            }
        }
    }

    fn controls(&self) -> &'static [ControlSpec] {
        CONTROLS
    }

    fn set_control(&mut self, id: &str, norm: f64) -> bool {
        let v = norm.clamp(0.0, 1.0);
        match id {
            "pluck_pos" => self.params.pluck_pos = v,
            "pick_hardness" => self.params.pick_hardness = v,
            "body_res" => {
                self.params.body_res = v;
                self.update_body_filters();
            }
            "damping" => self.params.damping = v,
            "course_detune" => self.params.course_detune = v,
            "jawari_buzz" => self.params.jawari_buzz = v,
            "sympathetic" => self.params.sympathetic = v,
            "tremolo" => self.params.tremolo = v,
            "tremolo_rate" => self.params.tremolo_rate = v,
            "pitch_glide" => self.params.pitch_glide = v,
            "brightness" => {
                self.params.brightness = v;
                self.update_body_filters();
            }
            "room" => {
                self.params.room = v;
                self.update_reverb();
            }
            "room_size" => {
                self.params.room_size = v;
                self.update_reverb();
            }
            "volume" => self.params.volume = v,
            _ => return false,
        }
        true
    }

    fn get_control(&self, id: &str) -> Option<f64> {
        Some(match id {
            "pluck_pos" => self.params.pluck_pos,
            "pick_hardness" => self.params.pick_hardness,
            "body_res" => self.params.body_res,
            "damping" => self.params.damping,
            "course_detune" => self.params.course_detune,
            "jawari_buzz" => self.params.jawari_buzz,
            "sympathetic" => self.params.sympathetic,
            "tremolo" => self.params.tremolo,
            "tremolo_rate" => self.params.tremolo_rate,
            "pitch_glide" => self.params.pitch_glide,
            "brightness" => self.params.brightness,
            "room" => self.params.room,
            "room_size" => self.params.room_size,
            "volume" => self.params.volume,
            _ => return None,
        })
    }

    fn set_wear(&mut self, wear: Wear) {
        self.wear = wear;
        self.update_body_filters();
    }

    fn wear(&self) -> Wear {
        self.wear
    }

    fn set_tuning_hz(&mut self, a4: f64) {
        self.a4_hz = a4.clamp(380.0, 520.0);
        self.sympathetic
            .retune(self.fs, self.a4_hz, &self.micro_cents, self.kind);
    }

    fn set_micro_tuning(&mut self, cents: [f64; 12]) {
        self.micro_cents = cents;
        self.sympathetic
            .retune(self.fs, self.a4_hz, &self.micro_cents, self.kind);
    }

    fn panic(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.sympathetic.clear();
        self.sustain_pedal = false;
        self.last_f0 = None;
    }

    fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let master_gain = self.params.volume * self.params.volume * self.spec.output_gain;
        let global_pitch_ratio = (self.pitch_bend_st / 12.0).exp2();
        let beta = (0.07 + 0.41 * self.params.pluck_pos).clamp(0.06, 0.49);
        let jawari = self.params.jawari_buzz.clamp(0.0, 1.0);
        let trem_depth = (self.params.tremolo + self.channel_press * 0.35).clamp(0.0, 1.0);
        let trem_hz = 4.0 + self.params.tremolo_rate * 10.0;
        let trem_inc = TWO_PI * trem_hz / self.fs;
        let symp_amt = self.params.sympathetic.clamp(0.0, 1.0);
        let spec = self.spec;
        let fs = self.fs;
        let params = self.params;
        let sustain = self.sustain_pedal;

        for i in 0..n {
            if self.ctrl_countdown == 0 {
                self.ctrl_countdown = CTRL_BLOCK;
                for v in &mut self.voices {
                    if v.active {
                        v.cur_f0 += (v.target_f0 - v.cur_f0) * v.glide_coeff;
                        v.pitch_stretch_st *= v.pitch_stretch_decay;
                        Self::configure_voice_strings(fs, spec, params, global_pitch_ratio, v);
                    }
                }
            }
            self.ctrl_countdown -= 1;

            let mut sum_l = 0.0;
            let mut sum_r = 0.0;
            let mut bridge_mono = 0.0;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }

                // Release damping when key released and sustain pedal up (scaled by MPE release velocity)
                let rel_mult = if v.held || sustain {
                    1.0
                } else {
                    spec.release_damp.powf(0.5 + v.release_vel)
                };

                // Tremolo re-plucking & amplitude modulation when held (channel + per-note MPE pressure)
                let v_trem_depth = (trem_depth + v.poly_press * 0.35).clamp(0.0, 1.0);
                let mut trem_exc = 0.0;
                let mut trem_amp = 1.0;
                if v_trem_depth > 1e-3 && v.held {
                    let prev_ph = v.trem_phase;
                    v.trem_phase += trem_inc;
                    if v.trem_phase >= TWO_PI {
                        v.trem_phase -= TWO_PI;
                    }
                    // Subtle rhythmic plectrum re-excitation on each tremolo half-cycle
                    if (prev_ph < PI && v.trem_phase >= PI) || v.trem_phase < prev_ph {
                        trem_exc = 0.14 * v_trem_depth * v.velocity * self.rng.next_bipolar();
                    }
                    trem_amp = 1.0 - 0.22 * v_trem_depth * (0.5 - 0.5 * v.trem_phase.cos());
                }

                // Primary pluck burst (shaped raised-cosine envelope over 0..attack_ms)
                let exc1 = if v.exc_rem > 0 {
                    let prog = 1.0 - (v.exc_rem as f64 / v.exc_total as f64);
                    let win = (PI * prog).sin();
                    v.exc_rem -= 1;
                    let noise = self.rng.next_bipolar();
                    let imp = if prog < 0.18 { 0.45 } else { 0.0 };
                    (noise * 0.78 + imp) * win * spec.attack_gain * v.velocity * v.wear_exc_scale
                } else {
                    0.0
                } + trem_exc;

                // Secondary string pluck burst (with realistic double-course stagger)
                let exc2 = if v.sec_delay_rem > 0 {
                    v.sec_delay_rem -= 1;
                    0.0
                } else if v.sec_exc_rem > 0 {
                    let prog = 1.0 - (v.sec_exc_rem as f64 / v.exc_total as f64);
                    let win = (PI * prog).sin();
                    v.sec_exc_rem -= 1;
                    let noise = self.rng.next_bipolar();
                    noise * 0.85 * win * spec.attack_gain * v.velocity * v.wear_exc_scale
                } else {
                    0.0
                } + trem_exc * 0.8;

                let comb1 = (v.primary.loop_delay * beta).max(1.0);
                let comb2 = (v.secondary.loop_delay * beta).max(1.0);

                let s1 = v.primary.tick(exc1, comb1, rel_mult, jawari, v.wear_buzz);
                let s2 = v
                    .secondary
                    .tick(exc2, comb2, rel_mult, jawari * 0.75, v.wear_buzz * 0.6);

                // Bridge / skin-head knock transient
                let knock = v.knock_bp.process(v.knock_imp);
                v.knock_imp = 0.0;

                let mono = ((s1 + s2 * spec.sec_mix) * (1.0 / (1.0 + 0.55 * spec.sec_mix))
                    + knock * 0.45)
                    * trem_amp;

                bridge_mono += mono;
                sum_l += mono * v.pan_l;
                sum_r += mono * v.pan_r;

                // Deactivate voice once fully decayed
                if v.exc_rem == 0 && v.sec_exc_rem == 0 && mono.abs() < 1e-6 {
                    v.quiet_samples += 1;
                    if v.quiet_samples > (fs * 0.25) as usize {
                        v.active = false;
                    }
                } else {
                    v.quiet_samples = 0;
                }
            }

            // 13-string sympathetic taraf / open-string resonance bank
            let (symp_l, symp_r) = self.sympathetic.process(bridge_mono, symp_amt);
            let mut sig_l = sum_l + symp_l;
            let mut sig_r = sum_r + symp_r;

            // Measured 3-band body chamber formants + spectral tilt + low-cut HP
            for b in &mut self.body_l {
                sig_l = b.process(sig_l);
            }
            for b in &mut self.body_r {
                sig_r = b.process(sig_r);
            }
            sig_l = self.hp_l.process(self.tilt_l.process(sig_l));
            sig_r = self.hp_r.process(self.tilt_r.process(sig_r));

            // Stereo stage ambience + DC blocker + soft limiter ceiling
            let (amb_l, amb_r) = self.reverb.process_stereo(sig_l, sig_r);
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

    const ALL_KINDS: [(WorldPluckedKind, u8, &str); 8] = [
        (WorldPluckedKind::SteelGuitar, 55, "SteelGuitar"),
        (WorldPluckedKind::TwelveString, 50, "TwelveString"),
        (WorldPluckedKind::Banjo, 62, "Banjo"),
        (WorldPluckedKind::Mandolin, 67, "Mandolin"),
        (WorldPluckedKind::Sitar, 52, "Sitar"),
        (WorldPluckedKind::Koto, 55, "Koto"),
        (WorldPluckedKind::Guzheng, 60, "Guzheng"),
        (WorldPluckedKind::Oud, 48, "Oud"),
    ];

    /// Autocorrelation F0 estimator for pitch accuracy verification.
    fn estimate_f0(sig: &[f32], fs: f64, expected_hz: f64) -> f64 {
        let min_lag = ((fs / (expected_hz * 1.35)) as usize).max(8);
        let max_lag = ((fs / (expected_hz * 0.70)) as usize).min(sig.len() / 2);
        let mut best_lag = min_lag;
        let mut best_corr = f64::NEG_INFINITY;
        for lag in min_lag..=max_lag {
            let mut num = 0.0;
            let mut den1 = 0.0;
            let mut den2 = 0.0;
            for i in 0..(sig.len() - lag) {
                let a = sig[i] as f64;
                let b = sig[i + lag] as f64;
                num += a * b;
                den1 += a * a;
                den2 += b * b;
            }
            let corr = num / (den1 * den2).sqrt().max(1e-18);
            if corr > best_corr {
                best_corr = corr;
                best_lag = lag;
            }
        }
        fs / best_lag as f64
    }

    #[test]
    fn all_eight_models_audible_in_tune_finite_and_bounded() {
        for &(kind, note, name) in &ALL_KINDS {
            let expected_hz = 440.0 * ((note as f64 - 69.0) / 12.0).exp2();
            for &fs in &[48_000.0, 96_000.0] {
                let mut synth = WorldPluckedSynth::new(kind, fs, 42);
                synth.set_control("room", 0.0);
                synth.note_on(note, 108);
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
                    peak > 0.03 && rms > 0.004,
                    "{name} @ {fs}Hz too quiet: peak={peak}, rms={rms}"
                );

                // Verify pitch accuracy in steady sustain window (80ms..320ms)
                let s0 = (fs * 0.08) as usize;
                let s1 = (fs * 0.32) as usize;
                let est = estimate_f0(&l[s0..s1], fs, expected_hz);
                let cents_err = 1200.0 * (est / expected_hz).log2().abs();
                assert!(
                    cents_err < 35.0,
                    "{name} @ {fs}Hz pitch off: expected={expected_hz:.1}Hz, got={est:.1}Hz ({cents_err:.1} cents)"
                );
            }
        }
    }

    #[test]
    fn controls_round_trip_and_cc_table_valid() {
        let mut synth = WorldPluckedSynth::new(WorldPluckedKind::Sitar, FS, 7);
        let table = synth.controls();
        assert_eq!(table.len(), 14);

        for (i, c) in table.iter().enumerate() {
            assert!(
                table[..i].iter().all(|o| o.id != c.id),
                "duplicate id {}",
                c.id
            );
            if let Some(cc) = c.cc {
                assert!(
                    !(102..=112).contains(&cc)
                        && ![6, 38, 98, 99, 100, 101].contains(&cc)
                        && cc < 120,
                    "control {} uses reserved CC {cc}",
                    c.id
                );
                assert!(
                    table[..i].iter().all(|o| o.cc != c.cc),
                    "duplicate CC {cc}"
                );
            }
            let v0 = synth.get_control(c.id).expect("readable control");
            assert!((0.0..=1.0).contains(&v0));
            assert!(synth.set_control(c.id, 0.41));
            assert!((synth.get_control(c.id).unwrap() - 0.41).abs() < 1e-12);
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
                let mut synth = WorldPluckedSynth::new(kind, FS, 19);
                if let Some(w) = wear {
                    synth.set_wear(w);
                }
                synth.note_on(note, 104);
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
            assert!(
                diff > 1e-4,
                "{name}: nonzero wear had negligible effect ({diff})"
            );
        }
    }

    #[test]
    fn sitar_jawari_and_sympathetic_increase_brightness_and_tail() {
        let render = |jawari: f64, symp: f64| {
            let mut s = WorldPluckedSynth::new(WorldPluckedKind::Sitar, FS, 13);
            s.set_control("room", 0.0);
            s.set_control("jawari_buzz", jawari);
            s.set_control("sympathetic", symp);
            s.note_on(52, 110);
            let n = (FS * 0.40) as usize;
            let (mut l, mut r) = (vec![0.0_f32; n], vec![0.0_f32; n]);
            s.render(&mut l, &mut r);
            let hf = (l
                .windows(2)
                .map(|w| ((w[1] - w[0]) as f64).powi(2))
                .sum::<f64>()
                / (n - 1) as f64)
                .sqrt();
            let rms = (l.iter().map(|&x| (x * x) as f64).sum::<f64>() / n as f64).sqrt();
            (rms, hf / rms.max(1e-9))
        };

        let (_, clean_hf) = render(0.0, 0.0);
        let (_, buzz_hf) = render(0.95, 0.0);
        assert!(
            buzz_hf > clean_hf * 1.08,
            "Sitar jawari_buzz should enrich high harmonics: buzz={buzz_hf}, clean={clean_hf}"
        );

        let (dry_rms, _) = render(0.6, 0.0);
        let (symp_rms, _) = render(0.6, 1.0);
        assert!(
            symp_rms > dry_rms * 1.01,
            "Sitar sympathetic bank should add resonant energy: symp={symp_rms}, dry={dry_rms}"
        );
    }

    #[test]
    fn mpe_per_note_methods_clean_and_finite() {
        for (kind, note, name) in ALL_KINDS {
            let mut synth = WorldPluckedSynth::new(kind, FS, 7);
            synth.note_on(note, 100);
            synth.note_bend(note, -1.25);
            synth.note_timbre(note, 0.85);
            synth.poly_pressure(note, 0.65);
            let (mut l, mut r) = (vec![0.0_f32; 4096], vec![0.0_f32; 4096]);
            synth.render(&mut l, &mut r);
            synth.note_off_velocity(note, 115);
            let (mut tl, mut tr) = (vec![0.0_f32; 4096], vec![0.0_f32; 4096]);
            synth.render(&mut tl, &mut tr);
            assert!(
                l.iter().chain(&r).chain(&tl).chain(&tr).all(|s| s.is_finite()),
                "{name} produced non-finite samples under MPE modulation"
            );
        }
    }
}
