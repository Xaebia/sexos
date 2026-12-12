//! Acoustic and electric pianos (`src/piano.rs`).
//!
//! Acoustic engine: every string of a unison is a set of modal oscillators (exact stiff-string
//! partials `f_k = k f0 sqrt(1 + B k^2)`), in physical units.
//!   - Felt hammer: nonlinear hysteretic spring `F = K c^p (1 + a dc/dt)` with register-dependent
//!     mass, stiffness and exponent, integrated against the string displacement at the strike
//!     point, so strike position, contact time, multiple contacts in the bass and re-striking a
//!     moving string all come out of the same ODE.
//!   - Unisons: 1/2/3 strings (+ the weakly radiating horizontal polarization in the bass) share
//!     the bridge. The resistive bridge coupling makes the in-phase motion decay fast and leaves a
//!     slow aftersound and beats when the strings are mistuned or struck unequally (Weinreich).
//!   - Longitudinal / phantom partials from the squared transverse motion, duplex scale
//!     resonators, per-partial damper felt, continuous half pedal, sostenuto, una corda (hammer
//!     shifts off one string onto softer felt), string-level sympathetic resonance through the
//!     bridge and a dense "open harp" resonator for the sustain pedal.
//!   - Soundboard: one table of modes. Partials get their complex left/right gain from the mode
//!     shapes at the note's bridge position and at two microphones (true stereo); hammer knock,
//!     key, damper and pedal noise run through the same modes as a live resonator bank.
//!   - Wear (`set_wear`): pin slippage, unison spread, slipped strings, compacted and grooved
//!     hammers, corroded and dead strings, hard or leaking dampers, action clatter, buzzes and a
//!     tired soundboard, drawn per note from the wear seed.
//!
//! Electric pianos: tine (Rhodes) and reed (Wurlitzer) modal bars with nonlinear pickups.

use crate::dsp::{midi_to_hz, Biquad, DcBlocker, DelayLine, OnePole, PinkNoise, Rng, TWO_PI};
use crate::instrument::{ControlGroup as G, ControlSpec, PmsInstrument};
use crate::reverb::StageAmbience;
use crate::wear::{Wear, WearDomain as W};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PianoKind {
    ConcertGrand,
    DreamEp,
    FeltUpright,
    HonkyTonk,
    Fortepiano,
    Rhodes,
    Wurlitzer,
}

impl PianoKind {
    pub fn from_name(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "dream" | "dream_ep" | "dreamep" | "studio_ep" => Self::DreamEp,
            "upright" | "felt" | "felt_upright" | "u4" => Self::FeltUpright,
            "honky" | "honkytonk" | "honky_tonk" | "worn" | "saloon" => Self::HonkyTonk,
            "forte" | "fortepiano" | "antique" | "historical" => Self::Fortepiano,
            "rhodes" | "tine" | "mk2" | "mkii" | "ep" => Self::Rhodes,
            "wurli" | "wurlitzer" | "reed" | "200a" => Self::Wurlitzer,
            _ => Self::ConcertGrand,
        }
    }

    /// True for tine/reed electric pianos using the bar-and-pickup engine (`EpVoice`).
    /// `DreamEp` uses the modal-string engine to exact-preserve its glassy electric-piano voice.
    pub fn is_electric(self) -> bool {
        matches!(self, Self::Rhodes | Self::Wurlitzer)
    }
}

// ---------------------------------------------------------------------------
// Controls. Values are normalized 0..1; 0.5 is neutral for every "scale" control.
// ---------------------------------------------------------------------------

macro_rules! controls {
    ($($idx:ident $id:literal $name:literal $grp:ident $cc:expr;)*) => {
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        #[derive(Clone, Copy)]
        #[repr(usize)]
        enum C { $($idx),*, COUNT }
        pub static CONTROLS: &[ControlSpec] = &[$(ControlSpec::new($id, $name, G::$grp, $cc)),*];
        const CIDX: &[C] = &[$(C::$idx),*];
    };
}

controls! {
    Sustain "sustain_pedal" "Sustain pedal (continuous)" Performance Some(64);
    Sostenuto "sostenuto_pedal" "Sostenuto pedal" Performance Some(66);
    UnaCorda "una_corda" "Soft pedal amount" Performance Some(67);
    Voicing "voicing" "Voicing (soft .. normal hammers)" Excitation Some(70);
    DampDur "damping_duration" "Damping duration" Mechanics Some(72);
    HammerNoise "hammer_noise" "Hammer noise" Excitation Some(73);
    Bright "brightness" "Soundboard cutoff" Resonator Some(74);
    Impedance "impedance" "Soundboard impedance (sustain length)" Resonator Some(75);
    Condition "condition" "Condition (mint .. worn out)" Mechanics None;
    HardP "hammer_hardness_piano" "Hammer hardness, piano" Excitation None;
    HardMf "hammer_hardness_mezzo" "Hammer hardness, mezzo" Excitation None;
    HardF "hammer_hardness_forte" "Hammer hardness, forte" Excitation None;
    Spectrum "spectrum_profile" "Spectrum profile (partial tilt)" Excitation None;
    Strike "strike_point" "Strike point" Excitation None;
    Unison "unison_width" "Unison width" Tuning None;
    Stretch "octave_stretch" "Octave stretching" Tuning None;
    Direct "direct_sound_duration" "Direct sound duration" Resonator None;
    Symp "sympathetic_resonance" "Sympathetic resonance" Resonator None;
    Duplex "duplex_scale" "Duplex scale resonance" Resonator None;
    BoardQ "q_factor" "Soundboard Q factor" Resonator None;
    StringLen "string_length" "String length (inharmonicity)" Resonator None;
    BoardSize "soundboard_size" "Soundboard size" Resonator None;
    Lid "lid_position" "Lid position" Space None;
    PedalNoise "pedal_noise" "Pedal noise" Mechanics None;
    KeyRelNoise "key_release_noise" "Key release noise" Mechanics None;
    DampPos "damper_position" "Damper position" Mechanics None;
    DampNoise "damper_noise" "Damper noise" Mechanics None;
    Quadratic "quadratic_effect" "Quadratic effect (phantom partials)" Resonator None;
    BloomE "blooming_energy" "Blooming energy" Resonator None;
    BloomI "blooming_inertia" "Blooming inertia" Resonator None;
    Pinch "pinch_harmonic" "Pinch harmonic (finger on the string)" Performance None;
    MicWidth "mic_width" "Microphone spacing" Space None;
    MicDist "mic_distance" "Microphone distance" Space None;
    Dynamics "dynamics" "Dynamics (velocity range)" Performance None;
    FeltMute "felt_mute" "Celeste felt strip" Excitation None;
    KeyNoise "key_noise" "Key and action noise" Mechanics None;
    Reverb "reverb" "Room" Space Some(91);
    Volume "volume" "Volume" Performance Some(7);
    Bark "bark" "Pickup bark (tine/reed to pickup gap)" Excitation None;
    PickupPos "pickup_position" "Pickup position (tine offset)" Excitation None;
    TremDepth "tremolo_depth" "Tremolo depth" Performance Some(1);
    TremRate "tremolo_rate" "Tremolo rate" Performance None;
}
const NC: usize = C::COUNT as usize;
/// Electric pianos expose the controls their mechanism has.
const EP_HIDE: [C; 19] = [
    C::Sostenuto, C::UnaCorda, C::Spectrum, C::Unison, C::Stretch, C::Direct, C::Symp, C::Duplex, C::BoardQ,
    C::StringLen, C::BoardSize, C::Lid, C::PedalNoise, C::DampPos, C::Quadratic, C::BloomE, C::BloomI,
    C::MicWidth, C::MicDist,
];

#[derive(Clone, Copy, Debug)]
pub struct PianoParams {
    pub kind: PianoKind,
    /// Concert A reference (Hz)
    pub tuning_hz: f64,
    /// Normalized control positions, indexed like `CONTROLS`.
    pub c: [f64; NC],
}

impl PianoParams {
    pub fn for_kind(kind: PianoKind) -> Self {
        let mut c = [0.5; NC];
        for (i, v) in [
            (C::Sustain, 0.0), (C::Sostenuto, 0.0), (C::UnaCorda, 0.0), (C::Voicing, 1.0), (C::Condition, 0.0),
            (C::Pinch, 0.0), (C::FeltMute, 0.0), (C::Lid, 1.0), (C::Bright, 1.0), (C::Volume, 0.75),
            (C::Reverb, 0.3), (C::TremDepth, 0.0), (C::Bark, 0.55),
        ] {
            c[i as usize] = v;
        }
        let mut set = |i: C, v: f64| c[i as usize] = v;
        match kind {
            PianoKind::ConcertGrand | PianoKind::DreamEp => {}
            PianoKind::FeltUpright => {
                set(C::FeltMute, 0.65);
                set(C::Lid, 0.5);
                set(C::Reverb, 0.24);
            }
            PianoKind::HonkyTonk => set(C::Reverb, 0.2),
            PianoKind::Fortepiano => set(C::Reverb, 0.3),
            PianoKind::Rhodes => {
                set(C::TremDepth, 0.32);
                set(C::TremRate, 0.42);
                set(C::Reverb, 0.24);
            }
            PianoKind::Wurlitzer => {
                set(C::TremDepth, 0.28);
                set(C::TremRate, 0.56);
                set(C::Bark, 0.6);
                set(C::Reverb, 0.2);
            }
        }
        Self { kind, tuning_hz: if kind == PianoKind::Fortepiano { 430.0 } else { 440.0 }, c }
    }
    #[inline]
    fn v(&self, i: C) -> f64 {
        self.c[i as usize]
    }
    /// Multiplier `2^(oct * (v - 0.5) * 2)`: exactly 1 at the neutral position.
    #[inline]
    fn mul(&self, i: C, oct: f64) -> f64 {
        2f64.powf(oct * 2.0 * (self.c[i as usize] - 0.5))
    }
}

// ---------------------------------------------------------------------------
// Scale design: what the builder chose for each register.
// ---------------------------------------------------------------------------

const AN: [f64; 8] = [21.0, 36.0, 48.0, 60.0, 72.0, 84.0, 96.0, 108.0];

fn anch(a: &[f64; 8], note: f64) -> f64 {
    let n = note.clamp(AN[0], AN[7]);
    let i = (0..7).rfind(|&i| n >= AN[i]).unwrap_or(0);
    let t = (n - AN[i]) / (AN[i + 1] - AN[i]);
    a[i] + t * (a[i + 1] - a[i])
}

/// Register anchors at A0 C2 C3 C4 C5 C6 C7 C8.
struct Scale {
    /// Bridge mobility seen by the string, dB.
    lvl: [f64; 8],
    /// Decay of one string through the bridge at its fundamental, dB/s.
    db1: [f64; 8],
    /// Internal + air loss at the fundamental, dB/s.
    dint: [f64; 8],
    /// Hammer voicing: felt stiffness trim in octaves.
    hard: [f64; 8],
    /// Striking point as a fraction of the speaking length.
    beta: [f64; 8],
    /// Mass of one string, grams.
    mass: [f64; 8],
    /// Hammer mass at A0 and C8, grams.
    hammer: (f64, f64),
    /// Internal loss growth, dB/s at 1 kHz (rises as f^1.6).
    hf: f64,
    /// Growth of the bridge loss above about 1.5 kHz (exponent).
    bq: f64,
    /// Built-in unison spread a tuner leaves (cents, 1 sigma).
    detune: f64,
    /// Lowest note with three strings, and with two.
    tri: u8,
    bi: u8,
    /// First key without a damper.
    undamped: u8,
    /// Soundboard: frequency scale, bass radiation corner (Hz), treble tilt (dB/oct above 1 kHz).
    board_f: f64,
    rad_fc: f64,
    tilt: f64,
    /// Key bed / hammer knock level.
    knock: f64,
    gain: f64,
    /// Fitted scalars (index, value); see the `t(i, default)` call sites for their meaning.
    fit: &'static [(usize, f64)],
}

/// Exact-preserved original `ConcertGrand` preset, now saved as `PianoKind::DreamEp`.
const DREAM_EP: Scale = Scale {
    lvl: [-1.18, 1.82, -1.18, -0.68, -1.18, 8.0, 9.0, 20.0],
    db1: [3.0, 4.84, 2.24, 1.9, 4.99, 8.0, 14.0, 24.0],
    dint: [0.08, 0.08, 0.92, 0.82, 1.16, 2.56, 3.5, 5.0],
    hard: [2.64, -1.08, 1.8, 1.19, 0.0, -2.0, -2.8, -1.0],
    beta: [0.1235, 0.1229, 0.1367, 0.112, 0.1179, 0.0858, 0.09, 0.07],
    mass: [260.0, 80.0, 10.6, 4.0, 1.9, 0.87, 0.42, 0.22],
    hammer: (11.5, 6.0),
    hf: 1.5,
    bq: 1.2,
    detune: 0.35,
    tri: 41,
    bi: 29,
    undamped: 89,
    board_f: 1.0,
    rad_fc: 90.0,
    tilt: 3.0,
    knock: 1.0,
    gain: 1.0,
    fit: &[(61, 1.0), (62, 0.42), (64, 1.064), (67, 3244.0), (68, 0.2), (69, 2.6), (70, 0.004), (71, 0.0118), (72, 0.0006), (74, 0.00005), (80, 1.5), (81, 0.00001), (84, 0.0027684), (85, 24.0), (86, 0.3), (87, 0.4), (88, 0.2), (90, 6.0), (91, -0.63), (92, 2220.3), (95, 5.0)],
};
const GRAND: Scale = Scale {
    lvl: [-1.1, 1.8, -1.1, -0.6, -0.9, 7.6, 9.0, 19.0],
    db1: [3.0, 4.4, 2.4, 2.2, 4.8, 7.8, 13.5, 22.0],
    dint: [0.08, 0.10, 0.80, 0.76, 1.12, 2.3, 3.3, 4.8],
    hard: [1.3, -1.1, 1.55, 1.05, 0.45, -0.5, -1.1, -0.2],
    beta: [0.1235, 0.1229, 0.135, 0.113, 0.117, 0.088, 0.09, 0.072],
    mass: [260.0, 80.0, 10.6, 4.0, 1.9, 0.87, 0.42, 0.22],
    hammer: (11.5, 6.0),
    hf: 1.5,
    bq: 1.2,
    detune: 0.90,
    tri: 41,
    bi: 29,
    undamped: 89,
    board_f: 1.0,
    rad_fc: 26.0,
    tilt: 3.6,
    knock: 1.0,
    gain: 1.0,
    fit: &[
        (61, 0.98),      // direct string gain (balanced with wooden soundboard modes)
        (62, 0.62),      // soundboard modal resonance (wooden body + natural stereo width)
        (64, 1.08),      // bridge mobility modulation
        (67, 3200.0),    // bridge loss corner Hz
        (68, 0.26),      // internal HF loss growth (natural bright-to-warm decay)
        (69, 3.6),       // treble tilt above fcrit (tames Bril above 4 kHz)
        (70, 0.0011),    // keybed / hammer knock into live soundboard
        (71, 0.017),     // felt-on-string attack air burst
        (72, 0.0006),    // key release thud
        (74, 0.00006),   // damper felt noise
        (75, 0.0004),    // pedal trapwork thud
        (80, 1.45),      // hall ambience multiplier
        (81, 0.0000050), // hammer force impulse into wooden soundboard resonator bank
        (84, 0.0027),    // open harp sympathetic body
        (85, 26.0),      // soundboard bass radiation corner Hz
        (86, 0.28),      // open harp pedal-up floor
        (87, 0.62),      // felt nonlinearity exponent offset (warm pp, crisp ff)
        (88, 0.18),      // felt hysteresis
        (90, 6.5),       // board ring-up Q
        (91, 1.65),      // presence lift below fcrit (1.5-3.5 kHz)
        (92, 2000.0),    // board coincidence frequency Hz
        (93, 2.0),       // bass radiation rolloff slope
        (95, 5.0),       // board RNG seed
    ],
};
const HONKY: Scale = Scale {
    mass: [150.0, 50.0, 9.0, 3.6, 1.8, 0.85, 0.42, 0.22],
    hammer: (9.5, 5.0),
    detune: 4.5,
    tri: 44,
    bi: 31,
    undamped: 90,
    board_f: 1.45,
    rad_fc: 140.0,
    tilt: 1.5,
    knock: 1.2,
    fit: &[(62, 0.64), (68, 0.8), (69, 4.6), (80, 1.2), (85, 50.0), (87, 0.4), (88, 0.2), (90, 20.0), (91, 4.2), (92, 1900.0), (94, 2.2), (96, -0.4), (97, 1.52), (98, 2.76), (99, -0.7)],
    ..DREAM_EP
};
const UPRIGHT: Scale = Scale { detune: 0.9, knock: 1.6, tilt: 3.5, fit: &[(97, 1.52), (98, 2.76)], ..HONKY };
const FORTE: Scale = Scale {
    mass: [60.0, 22.0, 5.0, 2.0, 1.0, 0.5, 0.25, 0.14],
    hammer: (3.2, 1.2),
    hf: 3.0,
    bq: 1.2,
    detune: 1.6,
    tri: 128,
    bi: 0,
    undamped: 128,
    board_f: 1.7,
    rad_fc: 150.0,
    tilt: 2.0,
    knock: 0.8,
    gain: 1.6,
    fit: &[(94, 1.2), (97, 2.8), (98, 2.4)],
    ..DREAM_EP
};

fn scale_of(kind: PianoKind) -> &'static Scale {
    match kind {
        PianoKind::DreamEp => &DREAM_EP,
        PianoKind::HonkyTonk => &HONKY,
        PianoKind::FeltUpright => &UPRIGHT,
        PianoKind::Fortepiano => &FORTE,
        _ => &GRAND,
    }
}

impl Scale {
    /// Fitted constant `i` (default `d`).
    fn t(&self, i: usize, d: f64) -> f64 {
        self.fit.iter().find(|x| x.0 == i).map_or(d, |x| x.1)
    }
    /// Register curve `which`, read at note `n`. Every piano uses the grand's curves, moved by a
    /// few numbers of its own (hammer hardness and its slope, loss factors, bridge mobility slope).
    fn a(&self, which: usize, a: &[f64; 8], n: f64) -> f64 {
        let y = anch(a, n);
        match which {
            0 => y + self.t(99, 0.0) * (n - 60.0) / 12.0,
            1 => y * self.t(97, 1.0),
            2 => y * self.t(98, 1.0),
            3 => y + self.t(94, 0.0) + self.t(96, 0.0) * (n - 60.0) / 12.0,
            _ => y,
        }
    }
}

/// Railsback stretched tuning offset in cents for MIDI key `m`.
fn railsback_cents(note: u8, stretch: f64) -> f64 {
    let m = note as f64;
    let d = if m < 50.0 {
        let x = 50.0 - m;
        (-0.014 * x * x).max(-11.5)
    } else {
        let x = m - 50.0;
        (0.0096 * x * x).min(28.0)
    };
    d * stretch
}

/// String inharmonicity coefficient `B(m)` (wound bass falling, plain steel rising).
fn inharmonicity_b(note: u8, kind: PianoKind) -> f64 {
    let m = note as f64;
    match kind {
        PianoKind::ConcertGrand | PianoKind::DreamEp => {
            let bass = if m < 44.0 { 2.2e-4 * 2.0_f64.powf((21.0 - m) / 5.2) } else { 0.0 };
            let treble_raw = 4.6e-4 * 2.0_f64.powf((m - 60.0) / 4.8);
            let treble = treble_raw / (1.0 + treble_raw / 0.011);
            (bass + treble).clamp(2.5e-5, 0.011)
        }
        PianoKind::HonkyTonk => {
            let bass = if m < 44.0 { 1.5e-4 * 2.0_f64.powf((21.0 - m) / 6.5) } else { 0.0 };
            let treble_raw = 2.7e-4 * 2.0_f64.powf((m - 60.0) / 5.8);
            let treble = treble_raw / (1.0 + treble_raw / 0.0072);
            (bass + treble).clamp(2.0e-5, 0.0075)
        }
        PianoKind::FeltUpright => {
            let bass = if m < 44.0 { 2.2e-4 * 2.0_f64.powf((39.0 - m) / 9.0) } else { 0.0 };
            let treble = 2.6e-4 * 2.0_f64.powf((m - 48.0) / 8.2);
            (bass + treble).clamp(5e-5, 0.012)
        }
        PianoKind::Fortepiano => {
            let bass = if m < 44.0 { 1.2e-4 * 2.0_f64.powf((39.0 - m) / 9.0) } else { 0.0 };
            let treble = 6.6e-5 * 2.0_f64.powf((m - 48.0) / 8.2);
            (bass + treble).clamp(3e-5, 0.008)
        }
        PianoKind::Rhodes | PianoKind::Wurlitzer => 0.0,
    }
}

/// Fixed deviate in [-1, 1) for a part of the instrument as built (not wear).
fn built(seed: u64, part: u32, salt: u32) -> f64 {
    Wear { amount: 0.0, seed: seed ^ 0xB111_7000, trim: [1.0; 5] }.part_gauss(part, salt)
}

// ---------------------------------------------------------------------------
// Soundboard: one table of modes, used analytically (per-partial stereo gains) and as a live
// resonator bank (knock, action and pedal noise).
// ---------------------------------------------------------------------------

const NM: usize = 112;

struct Board {
    f: [f32; NM],
    q: [f32; NM],
    /// Half-waves of the mode along the bridge, and its phase there.
    m: [f32; NM],
    ph: [f32; NM],
    /// Radiation of the mode towards the left / right microphone.
    rl: [f32; NM],
    rr: [f32; NM],
    a1: [f32; NM],
    a2: [f32; NM],
    y1: [f32; NM],
    y2: [f32; NM],
    kl: [f32; NM],
    kr: [f32; NM],
}

impl Board {
    fn new(fs: f64, fscale: f64, seed: u64) -> Self {
        let mut b = Self {
            f: [0.0; NM], q: [0.0; NM], m: [0.0; NM], ph: [0.0; NM], rl: [0.0; NM], rr: [0.0; NM],
            a1: [0.0; NM], a2: [0.0; NM], y1: [0.0; NM], y2: [0.0; NM], kl: [0.0; NM], kr: [0.0; NM],
        };
        let mut r = Rng::new(0x504D_5342 + seed);
        let mut f = 52.0;
        for n in 0..NM {
            let fm = f * fscale;
            let q = 14.0 + 10.0 / (1.0 + f / 400.0);
            b.f[n] = fm as f32;
            b.q[n] = q as f32;
            b.m[n] = (0.5 + 0.9 * (f / 50.0).sqrt()) as f32;
            b.ph[n] = (std::f64::consts::PI * r.next_unipolar()) as f32;
            // The lowest modes move the whole board: both microphones see the same sign.
            let c = (-f / 300.0).exp();
            let rl = r.next_bipolar();
            let rr = c * rl.signum() * (0.4 + 0.6 * rl.abs()) + (1.0 - c * c).sqrt() * r.next_bipolar();
            b.rl[n] = rl as f32;
            b.rr[n] = rr as f32;
            if fm < 0.45 * fs {
                let rad = (-std::f64::consts::PI * fm / (q * fs)).exp();
                let w = TWO_PI * fm / fs;
                b.a1[n] = (2.0 * rad * w.cos()) as f32;
                b.a2[n] = (rad * rad) as f32;
                // An impulse rings each mode at unit amplitude; a knock carries mostly low modes.
                let kin = w.sin() / (1.0 + (fm / 320.0).powf(1.4));
                b.kl[n] = (kin * rl) as f32;
                b.kr[n] = (kin * rr) as f32;
            }
            f += f64::max(22.0, 0.035 * f) * (0.6 + 0.8 * r.next_unipolar());
        }
        b
    }

    #[inline]
    fn tick(&mut self, x: f32) -> (f32, f32) {
        let (mut l, mut r) = (0.0f32, 0.0f32);
        for n in 0..NM {
            let y = x + self.a1[n] * self.y1[n] - self.a2[n] * self.y2[n];
            self.y2[n] = self.y1[n];
            self.y1[n] = y;
            l += self.kl[n] * y;
            r += self.kr[n] * y;
        }
        (l, r)
    }

    fn reset(&mut self) {
        self.y1 = [0.0; NM];
        self.y2 = [0.0; NM];
    }

    /// Mode amplitudes at bridge position `xb` (0 = bass end, 1 = treble end).
    fn shape(&self, xb: f64, an: &mut [f32; NM]) {
        for n in 0..NM {
            an[n] = ((std::f64::consts::PI * self.m[n] as f64 * xb + self.ph[n] as f64).sin()) as f32;
        }
    }

    /// Resonant part of the bridge-to-microphone transfer at `f`: (L re, L im, R re, R im, drive).
    /// `j` walks up the mode table as the caller's partials rise. `drive` is the real part of the
    /// bridge mobility (how fast the string loses energy into the board near this frequency).
    fn resp(&self, an: &[f32; NM], f: f64, qs: f64, wide: f64, j: &mut usize) -> [f64; 5] {
        while *j < NM && (self.f[*j] as f64) < f {
            *j += 1;
        }
        let mut o = [0.0; 5];
        for n in j.saturating_sub(8)..(*j + 8).min(NM) {
            let (fm, q) = (self.f[n] as f64, self.q[n] as f64 * qs);
            let (a, b) = (fm * fm - f * f, f * fm / q);
            let d = fm * fm / (a * a + b * b);
            let (hr, hi) = (d * a, -d * b);
            let w = an[n] as f64 / q;
            let (rl, rr) = (self.rl[n] as f64, self.rr[n] as f64);
            let (gl, gr) = (w * (rl + (1.0 - wide) * 0.5 * (rr - rl)), w * (rr + (1.0 - wide) * 0.5 * (rl - rr)));
            o[0] += gl * hr;
            o[1] += gl * hi;
            o[2] += gr * hr;
            o[3] += gr * hi;
            o[4] -= an[n] as f64 * w * hi;
        }
        o
    }
}

// ---------------------------------------------------------------------------
// Wear: what age has done to one key (deterministic per seed, zero when mint).
// ---------------------------------------------------------------------------

struct NoteWear {
    cents: f64,
    uni: [f64; 3],
    hard: f64,
    we: [f64; 3],
    beta: f64,
    hf: f64,
    dead: f64,
    damp: f64,
    leak: f64,
    knock: f64,
    buzz: f64,
    db: f64,
    lvl: f64,
}

fn note_wear(w: &Wear, note: u8, wound: bool) -> NoteWear {
    let n = note as u32;
    let (t, x, l, nz, s) = (w.level(W::Tuning), w.level(W::Exciter), w.level(W::Loss), w.level(W::Noise), w.level(W::Structure));
    let g = |salt: u32| w.part_gauss(n, salt);
    let ph = |k: u32| w.part(1000 + k, 7) * std::f64::consts::PI;
    let nf = note as f64;
    // Pins slip: the whole piano sinks, sections drift together, single notes scatter.
    let drift = (0.21 * nf + ph(0)).sin() + (0.083 * nf + ph(1)).sin();
    let cents = -95.0 * t.powf(1.8) + 26.0 * t.powf(1.8) * g(1) + 8.4 * t.powf(1.5) * drift;
    let killer = (-((nf - 78.0) / 10.0).powi(2)).exp();
    let top = ((nf - 96.0) / 12.0).clamp(0.0, 1.0);
    let mut uni = [0.0; 3];
    let mut we = [0.0; 3];
    for k in 0..3u32 {
        // Unison strings wander apart; now and then one slips badly.
        uni[k as usize] = 13.0 * t.powf(1.6) * w.part_gauss(n * 4 + k, 2) - 45.0 * t * w.fault(n * 4 + k, 3, W::Tuning, 0.10);
        // Grooved hammer faces hit the strings unequally; a worn hammer can half-miss one.
        we[k as usize] = 0.45 * x * w.part(n * 4 + k, 5) - 0.7 * w.fault(n * 4 + k, 6, W::Exciter, 0.08);
    }
    NoteWear {
        cents,
        uni,
        // Compacted felt is harder, and never evenly so.
        // ... and the small top hammers, cut through by the wire, go dull and weak.
        hard: x * (0.3 + 0.7 * g(4)) - 3.3 * x * top,
        we,
        beta: 1.0 + 0.12 * x * g(7),
        // Corroded strings lose their upper partials; old wound strings go dead.
        hf: 1.0 + l * (3.0 + 2.0 * g(8).abs()),
        dead: w.fault(n, 9, W::Loss, if wound { 0.35 } else { 0.06 }),
        // Hardened damper felt stops the string less well; some dampers leak.
        damp: 1.0 - 0.6 * l * (0.5 + 0.5 * w.part(n, 10).abs()),
        leak: w.fault(n, 11, W::Loss, 0.07),
        knock: (1.0 + nz * (2.5 + g(12))).max(0.3),
        buzz: w.fault(n, 13, W::Noise, 0.12) + w.fault(n, 14, W::Structure, 0.10),
        // A soundboard that lost its crown drains the strings faster, worst in the fifth/sixth octave.
        db: 1.0 + s * (0.8 + 1.2 * killer),
        lvl: -s * (2.0 + 3.0 * killer) - 11.0 * x * top,
    }
}

// ---------------------------------------------------------------------------
// Hammer
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct Hammer {
    active: bool,
    fresh: bool,
    touched: bool,
    y: f64,
    v: f64,
    m: f64,
    k: f64,
    p: f64,
    hyst: f64,
    /// Velocity the strike point gains per newton-second (truncated modal sum).
    adm: f64,
    dt: f64,
    /// Contact substeps. Treble felt is so stiff against so light a string that a coarse
    /// step makes the contact chatter, which rings the top partials.
    sub: u32,
}

impl Hammer {
    /// One sample against a string at `ys` moving at `vs`; returns the mean force (N).
    #[inline]
    fn step(&mut self, ys: f64, vs: f64) -> f64 {
        if self.fresh {
            self.fresh = false;
            self.y = ys;
        }
        let inv = 1.0 / self.sub as f64;
        let h = self.dt * inv;
        let (mut yl, mut vl, mut sum, mut c) = (ys, vs, 0.0, 0.0);
        for _ in 0..self.sub {
            c = self.y - yl;
            let f = if c > 0.0 {
                self.touched = true;
                (self.k * c.powf(self.p) * (1.0 + self.hyst * (self.v - vl))).clamp(0.0, 4.0e3)
            } else {
                0.0
            };
            self.v -= f / self.m * h;
            self.y += self.v * h;
            vl += self.adm * f * h;
            yl += vl * h;
            sum += f;
        }
        if (self.touched && c <= 0.0 && self.v < vl) || self.y - ys < -0.01 {
            self.active = false;
        }
        sum * inv
    }
}

// ---------------------------------------------------------------------------
// One key: up to three coupled strings of modal partials.
// ---------------------------------------------------------------------------

const KP: usize = 100;
const CTRL: u32 = 16;
/// Speaking length (m) at the register anchors.
const LEN: [f64; 8] = [2.0, 1.6, 1.2, 0.65, 0.34, 0.17, 0.09, 0.05];
/// Bridge mobility used for string-to-string coupling (m/s per N).
const Y_BRIDGE: f64 = 1.0e-3;

struct Ctx<'a> {
    fs: f64,
    p: &'a PianoParams,
    sc: &'static Scale,
    wear: Wear,
    seed: u64,
    board: &'a Board,
    micro: &'a [f64; 12],
    una: f64,
    timbre: f64,
}

struct Voice {
    active: bool,
    note: u8,
    key_held: bool,
    sost: bool,
    no_damper: bool,
    age: u64,
    k: usize,
    kact: usize,
    nslot: usize,
    nstr: usize,
    re: [[f32; KP]; 3],
    im: [[f32; KP]; 3],
    e: [[f32; KP]; 3],
    sn: [[f32; KP]; 3],
    w: [[f32; KP]; 3],
    loss: [f32; KP],
    kap: [f32; KP],
    dmp: [f32; KP],
    dfull: [f32; KP],
    gin: [f32; KP],
    gsy: [f32; KP],
    hy: [f32; KP],
    hv: [f32; KP],
    al: [f32; KP],
    bl: [f32; KP],
    ar: [f32; KP],
    br: [f32; KP],
    gb: [f32; KP],
    ph2: [f32; KP],
    ph11: [f32; KP],
    sr: [f32; KP],
    si: [f32; KP],
    xi: [f32; KP],
    wr: [f32; 3],
    we: [f32; 3],
    we0: [f32; 3],
    inv_ns: f32,
    ham: Hammer,
    ham_age: u32,
    adm: f64,
    w_hard: f64,
    w_knock: f64,
    leak: f32,
    own: f32,
    g_damp: f32,
    g_over: f32,
    g_last: f32,
    pinch_last: f32,
    damp_slew: f32,
    ratio: f32,
    q_gain: f32,
    q_dc: f32,
    q_dc2: f32,
    q_hp: f32,
    long: [f32; 5],
    bloom: f32,
    bloom_e: f32,
    bloom_c: f32,
    dup: [[f32; 6]; 3],
    gdu: f32,
    buzz: f32,
    buzz_thr: f32,
    buzz_prev: f32,
    env: f32,
    tick_n: u32,
    /// Ring-up of the soundboard under the fundamental and under the upper partials.
    ring: [f32; 2],
    ring_c: [f32; 2],
}

impl Voice {
    fn new() -> Self {
        Self {
            active: false, note: 60, key_held: false, sost: false, no_damper: false, age: 0, k: 0, kact: 0,
            nslot: 3, nstr: 3,
            re: [[0.0; KP]; 3], im: [[0.0; KP]; 3], e: [[0.0; KP]; 3], sn: [[0.0; KP]; 3], w: [[0.0; KP]; 3],
            loss: [0.0; KP], kap: [0.0; KP], dmp: [1.0; KP], dfull: [1.0; KP], gin: [0.0; KP], gsy: [0.0; KP],
            hy: [0.0; KP], hv: [0.0; KP], al: [0.0; KP], bl: [0.0; KP], ar: [0.0; KP], br: [0.0; KP],
            gb: [0.0; KP], ph2: [0.0; KP], ph11: [0.0; KP], sr: [0.0; KP], si: [0.0; KP], xi: [0.0; KP],
            wr: [0.0; 3], we: [0.0; 3], we0: [0.0; 3], inv_ns: 1.0, ham: Hammer::default(), ham_age: 0, adm: 0.0,
            w_hard: 0.0, w_knock: 1.0, leak: 0.0, own: 0.0, g_damp: 0.0, g_over: 0.0, g_last: -1.0, pinch_last: 0.0,
            damp_slew: 0.1, ratio: 1.0, q_gain: 0.0, q_dc: 0.0, q_dc2: 0.0, q_hp: 0.01, long: [0.0; 5], bloom: 0.0, bloom_e: 0.0,
            bloom_c: 0.0, dup: [[0.0; 6]; 3], gdu: 0.0, buzz: 0.0, buzz_thr: 1.0, buzz_prev: 0.0, env: 0.0, tick_n: 0,
            ring: [1.0; 2], ring_c: [0.01; 2],
        }
    }

    fn clear(&mut self) {
        self.re = [[0.0; KP]; 3];
        self.im = [[0.0; KP]; 3];
        for d in &mut self.dup {
            d[0] = 0.0;
            d[1] = 0.0;
        }
        self.long[3] = 0.0;
        self.long[4] = 0.0;
        self.own = 0.0;
        self.q_dc = 0.0;
        self.q_dc2 = 0.0;
        self.buzz_prev = 0.0;
        self.env = 0.0;
        self.g_damp = 0.0;
        self.g_over = 0.0;
        self.g_last = -1.0;
        self.dmp = [1.0; KP];
        self.ham.active = false;
    }

    /// Lay out the strings of `note`: partial frequencies, losses, hammer and bridge coupling,
    /// and the complex gain of every partial at the two microphones.
    fn design(&mut self, x: &Ctx, note: u8, ratio: f32) {
        let (p, sc, fs) = (x.p, x.sc, x.fs);
        let n = note as f64;
        let pi = std::f64::consts::PI;
        let nstr = if note >= sc.tri { 3 } else if note >= sc.bi { 2 } else { 1 };
        let nw = note_wear(&x.wear, note, nstr < 3 && p.kind != PianoKind::Fortepiano);
        let b_inh = inharmonicity_b(note, p.kind) * p.mul(C::StringLen, -2.0);
        let stretch = match p.kind {
            PianoKind::FeltUpright => 0.75,
            PianoKind::Fortepiano => 0.3,
            _ => 1.0,
        } * 2.0 * p.v(C::Stretch);
        let cents = railsback_cents(note, stretch) + x.micro[note as usize % 12] + nw.cents;
        let f1 = midi_to_hz(n + cents / 100.0) * p.tuning_hz / 440.0;
        let f0 = f1 / (1.0 + b_inh).sqrt();
        let ms = anch(&sc.mass, n) * 1e-3;
        let z = 2.0 * f1 * ms;

        let uw = sc.detune * p.mul(C::Unison, 2.0);
        let mut cs = [0.0; 3];
        self.wr = [0.0; 3];
        self.we0 = [0.0; 3];
        // The tuner sets the unison as a whole: its strings scatter around the note, not away from it.
        let centre = (0..nstr).map(|s| built(x.seed, note as u32 * 4 + s as u32, 1).clamp(-1.6, 1.6)).sum::<f64>() / nstr as f64;
        for s in 0..3 {
            let part = note as u32 * 4 + s as u32;
            let d = built(x.seed, part, 1).clamp(-1.6, 1.6);
            if s < nstr {
                cs[s] = uw * (d - centre) + nw.uni[s];
                self.wr[s] = 1.0;
                self.we0[s] = (1.0 + 0.04 * built(x.seed, part, 2) + nw.we[s]).max(0.05) as f32;
            } else if s == nstr {
                // Horizontal polarization: barely struck, barely coupled to the bridge, rings on.
                cs[s] = 0.5 + 0.4 * d + nw.uni[0];
                self.wr[s] = 0.22;
                self.we0[s] = 0.10;
            }
        }
        self.we = self.we0;
        self.nstr = nstr;
        self.nslot = (nstr + 1).min(3);
        self.inv_ns = 1.0 / nstr as f32;
        self.note = note;
        self.no_damper = note >= sc.undamped;
        self.w_hard = nw.hard;
        self.w_knock = nw.knock;
        self.leak = nw.leak as f32;
        self.ratio = ratio;

        let fmax = (0.42 * fs).min(16_000.0);
        let beta = (sc.a(4, &sc.beta, n) * p.mul(C::Strike, 1.0) * nw.beta).clamp(0.02, 0.45);
        let dbeta = (beta * 1.25 * p.mul(C::DampPos, 1.0)).min(0.5);
        let imp = p.mul(C::Impedance, 1.5);
        let db1 = sc.a(1, &sc.db1, n) * nw.db / imp / p.mul(C::Direct, 1.0);
        let dint = sc.a(2, &sc.dint, n) / imp;
        let hf = sc.t(68, sc.hf) * nw.hf * (1.0 + 6.0 * nw.dead);
        let drate = (140.0 + 60.0 * ((n - 21.0) / 39.0).min(1.0)) * nw.damp / p.mul(C::DampDur, 2.0);
        let struct_w = x.wear.level(W::Structure);

        // Bridge position, microphones, lid.
        let xb = ((n - 21.0) / 87.0).clamp(0.0, 1.0);
        let mut an = [0.0f32; NM];
        x.board.shape(xb, &mut an);
        let half = 0.7 * p.v(C::MicWidth);
        let dist = 0.6 * p.mul(C::MicDist, 1.5);
        let xs = (xb - 0.5) * 1.4;
        let rm = [(xs + half).hypot(dist), (xs - half).hypot(dist)];
        let am = [(0.6 / dist).sqrt() * dist / rm[0], (0.6 / dist).sqrt() * dist / rm[1]];
        let lid = p.v(C::Lid);
        let (refl, dlid) = (0.35 * lid, [0.5 / 343.0, 0.8 / 343.0]);
        let fcut = 400.0 * 2f64.powf(5.5 * p.v(C::Bright));
        let size = p.mul(C::BoardSize, 0.5);
        let qs = p.mul(C::BoardQ, 1.0) * (1.0 - 0.5 * struct_w);
        let wide = (2.0 * p.v(C::MicWidth)).min(1.0);
        let prof = 6.0 * (p.v(C::Spectrum) - 0.5);
        let rad_fc = sc.t(85, sc.rad_fc) / size * (1.0 + struct_w);
        let gain0 = z * 10f64.powf((sc.a(0, &sc.lvl, n) + nw.lvl) / 20.0) * sc.gain * sc.t(60, 0.03);
        let (direct, cres) = (sc.t(61, 1.0), sc.t(62, 1.2));
        let sy = p.mul(C::Symp, 2.0) * 2.0 * f1 / fs * Y_BRIDGE * sc.t(63, 1.0);

        let (mut j, mut k, mut adm) = (0usize, 0usize, 0.0);
        while k < KP {
            let kk = (k + 1) as f64;
            let fk = kk * f0 * (1.0 + b_inh * kk * kk).sqrt();
            if fk >= fmax {
                break;
            }
            for s in 0..3 {
                self.w[s][k] = (TWO_PI * fk * 2f64.powf(cs[s] / 1200.0) / fs) as f32;
            }
            let o = x.board.resp(&an, fk * size, qs, wide, &mut j);
            let di = dint + hf * (fk / 1000.0).powf(1.6);
            self.loss[k] = (1.0 - 10f64.powf(-di / (20.0 * fs))) as f32;
            let hf_modal = 1.0 / (1.0 + (fk / 1200.0).powi(2));
            let o4_eff = o[4] * hf_modal + 1.0 * (1.0 - hf_modal);
            let ymod = (0.6 + sc.t(64, 1.0) * o4_eff).clamp(0.4, 2.5);
            let bq = |f: f64| 1.0 + (f / sc.t(67, 1500.0)).powf(sc.bq);
            let db = db1 * bq(fk) / bq(f1) * ymod;
            self.kap[k] = (std::f64::consts::LN_10 / 20.0 * db / fs).min(0.03) as f32;
            let sb = (kk * pi * beta).sin();
            adm += sb * sb;
            self.gin[k] = (2.0 * sb / (ms * fs)) as f32;
            self.hy[k] = (sb / (TWO_PI * fk)) as f32;
            self.hv[k] = sb as f32;
            let sd = (kk * pi * dbeta).sin();
            self.dfull[k] = 10f64.powf(-drate * (0.3 + sd * sd) * (1.0 + fk / 3000.0) / (20.0 * fs)) as f32;
            // Radiation efficiency climbs up to the board's coincidence frequency, then the treble tilts away.
            let fcrit = sc.t(92, 2000.0);
            let tilt = sc.t(69, sc.tilt) * (fk / fcrit).max(1.0).log2() - sc.t(91, 0.0) * (fk.min(fcrit) / 1000.0).log2()
                + 2.5 * (1.0 - lid) * (fk / 500.0).max(1.0).log2();
            // An unbaffled board cancels its own bass: steep roll-off below the corner.
            let rad = (fk * fk / (fk * fk + rad_fc * rad_fc)).powf(sc.t(93, 2.0)) * 10f64.powf((prof * kk.log2() - tilt) / 20.0)
                / (1.0 + (fk / fcut).powi(4)).sqrt();
            let g = gain0 * rad;
            let om = TWO_PI * fk;
            let mut c = [0.0; 4];
            // Above ~1.2 kHz a spruce soundboard enters the diffuse Schroeder modal-overlap
            // regime and lid reflections scatter rather than forming razor-sharp combs.
            let hf_modal = 1.0 / (1.0 + (fk / 1350.0).powi(2));
            let cres_k = cres * (0.22 + 0.78 * hf_modal);
            let refl_k = refl * (0.25 + 0.75 * (1.0 / (1.0 + (fk / 1500.0).powi(2))));
            for m in 0..2 {
                let (mut sr, mut si) = (direct + cres_k * o[2 * m], cres_k * o[2 * m + 1]);
                if fk > 1100.0 {
                    let mag = sr.hypot(si).max(1e-9);
                    let lo = direct * 0.72;
                    let hi = direct * 1.42;
                    let clamped = mag.clamp(lo, hi);
                    if (clamped - mag).abs() > 1e-9 {
                        let s = clamped / mag;
                        sr *= s;
                        si *= s;
                    }
                }
                let (s1, c1) = (-om * rm[m] / 343.0).sin_cos();
                let (s2, c2) = (-om * (rm[m] / 343.0 + dlid[m])).sin_cos();
                let (pr, pim) = (c1 + refl_k * c2, s1 + refl_k * s2);
                c[2 * m] = g * am[m] * (sr * pr - si * pim);
                c[2 * m + 1] = g * am[m] * (sr * pim + si * pr);
            }
            // out = Re(G (im - i re)) = G.re * im + G.im * re
            self.bl[k] = c[0] as f32;
            self.al[k] = c[1] as f32;
            self.br[k] = c[2] as f32;
            self.ar[k] = c[3] as f32;
            self.gb[k] = z as f32;
            self.gsy[k] = sy as f32;
            // Phantoms that would land above Nyquist are left out, not folded back.
            let top = (2.0 * fk < 0.42 * fs) as u32 as f64;
            self.ph2[k] = (top / (1.0 + b_inh * kk * kk)) as f32;
            self.ph11[k] = (top / ((1.0 + b_inh * kk * kk) * (1.0 + b_inh * (kk + 1.0) * (kk + 1.0))).sqrt()) as f32;
            k += 1;
        }
        self.k = k.max(1);
        self.kact = self.k;
        self.ph11[self.k - 1] = 0.0;
        self.adm = 2.0 * adm / (nstr as f64 * ms);
        self.set_rotation();

        // A board mode needs about Q/(pi f) to answer: the tone swells in behind the knock.
        for (i, f) in [f1, 3.0 * f1].into_iter().enumerate() {
            let tau = (sc.t(90, 14.0) / (pi * f)).clamp(0.0005, 0.03);
            self.ring_c[i] = (1.0 - (-1.0 / (fs * tau)).exp()) as f32;
        }
        self.ring = [1.0; 2];
        // Longitudinal force from the squared slope, radiated through the rocking bridge.
        let ct = 2.0 * anch(&LEN, n) * f1;
        let gavg = gain0 * 0.08;
        self.q_gain = (p.mul(C::Quadratic, 2.0) * sc.t(65, 1.5) * z * 56.0 / ct * gavg * self.inv_ns as f64) as f32;
        // Only the double-frequency part radiates; the slow tension swell does not.
        self.q_hp = (1.0 - (-TWO_PI * 3.0 * f1 / fs).exp()) as f32;
        let fl = (if nstr < 3 { 3000.0 } else { 5000.0 }) / (2.0 * anch(&LEN, n));
        self.long = [0.0; 5];
        if fl < 0.4 * fs {
            let (r, w) = ((-pi * fl / (150.0 * fs)).exp(), TWO_PI * fl / fs);
            self.long = [((1.0 - r * r) * w.sin() * 8.0) as f32, (2.0 * r * w.cos()) as f32, (r * r) as f32, 0.0, 0.0];
        }
        self.bloom_e = (2.0 * p.v(C::BloomE)) as f32;
        self.bloom_c = (1.0 / (fs * 0.3 * p.mul(C::BloomI, 2.5))) as f32;

        // Duplex scale: undamped string ends behind the bridge of the plain-wire trichords.
        self.gdu = 0.0;
        for d in 0..3 {
            let fd = f1 * (d as f64 + 2.0) * 2f64.powf(built(x.seed, note as u32, 20 + d as u32) * 12.0 / 1200.0);
            self.dup[d] = [0.0; 6];
            if nstr >= 2 && note >= 55 && fd < fmax {
                let (r, w) = (10f64.powf(-30.0 / (20.0 * fs)), TWO_PI * fd / fs);
                let s = if built(x.seed, note as u32, 30 + d as u32) > 0.0 { 1.0 } else { -1.0 };
                self.dup[d] = [0.0, 0.0, (1.0 - r * w.cos()) as f32, (r * w.sin()) as f32, (0.6 * gain0 * am[0]) as f32, (0.6 * s * gain0 * am[1]) as f32];
                self.gdu = (p.mul(C::Duplex, 2.0) * sc.t(66, 1.5) * 2.0 * fd / fs * Y_BRIDGE) as f32;
            }
        }
        self.buzz = nw.buzz as f32;
        self.buzz_thr = (0.2 * z * nstr as f64) as f32;
    }

    /// Per-sample rotation of every partial at the current bend ratio.
    fn set_rotation(&mut self) {
        for s in 0..3 {
            for i in 0..self.k {
                let w = (self.w[s][i] * self.ratio) as f64;
                let (sn, cs) = w.min(3.0).sin_cos();
                let loss = self.loss[i] as f64;
                let h = (0.5 * w.min(3.0)).sin();
                self.e[s][i] = (2.0 * h * h + loss * cs) as f32;
                self.sn[s][i] = ((1.0 - loss) * sn) as f32;
            }
        }
    }

    /// Throw the hammer. Returns its speed (m/s).
    fn strike(&mut self, x: &Ctx, vel: f64) -> f64 {
        let (p, sc) = (x.p, x.sc);
        let n = self.note as f64;
        let d = n - 21.0;
        let felt = p.v(C::FeltMute);
        let grand = matches!(p.kind, PianoKind::ConcertGrand | PianoKind::DreamEp | PianoKind::Fortepiano);
        let una = x.una;
        self.we = self.we0;
        if grand && self.nstr >= 2 && (self.nstr == 3 || p.kind == PianoKind::Fortepiano) {
            self.we[0] *= (1.0 - 0.97 * una) as f32;
        }
        // Three voicing depths: the blow reaches deeper felt as it gets harder, never one layer alone.
        let hw = [0.25, 0.6, 0.95].map(|c: f64| (-((vel - c) / 0.3).powi(2)).exp());
        let hard = [C::HardP, C::HardMf, C::HardF].iter().zip(hw).map(|(&i, w)| 5.0 * (p.v(i) - 0.5) * w).sum::<f64>()
            / hw.iter().sum::<f64>();
        let oct = sc.a(3, &sc.hard, n) + hard - 3.0 * (1.0 - p.v(C::Voicing)) + self.w_hard + 4.0 * (x.timbre - 0.5)
            - if grand { 3.0 * una } else { 0.0 }
            - 6.0 * felt;
        let v0 = 5.0 * vel.powf(1.3 * p.mul(C::Dynamics, 1.0)) * if grand { 1.0 } else { 1.0 - 0.3 * una };
        let dp = sc.t(87, 0.0);
        self.ham = Hammer {
            active: true,
            fresh: true,
            touched: false,
            y: 0.0,
            v: v0,
            m: (sc.hammer.0 + (sc.hammer.1 - sc.hammer.0) * d / 87.0) * 1e-3 * (1.0 + 0.5 * felt) * sc.a(5, &[1.0; 8], n),
            // Felt law after Chaigne & Askenfelt (C2 4e8 N/m^2.3, C4 4.5e9 N/m^2.5, C7 1e12 N/m^3). `dp`
            // steepens it about a 0.5 mm compression: softer at pp, harder at ff, same at mf.
            k: 10f64.powf(if n < 60.0 { 9.653 + 0.0439 * (n - 60.0) } else { 9.653 + 0.0652 * (n - 60.0) }) * 2f64.powf(oct) * 5e-4f64.powf(-dp),
            p: dp + if n < 60.0 { (2.5 + 0.00833 * (n - 60.0)).max(2.2) } else { (2.5 + 0.0139 * (n - 60.0)).min(3.2) },
            hyst: sc.t(88, 0.12),
            adm: self.adm,
            dt: 1.0 / x.fs,
            sub: (4.0 * 2f64.powf((n - 66.0) / 8.0)).clamp(4.0, 48.0) as u32,
        };
        self.ham_age = 0;
        self.kact = self.k;
        self.bloom = 0.0;
        v0
    }

    /// Slow housekeeping: damper felt, bend, pruning of dead partials, end of voice.
    fn ctrl(&mut self, lift: f32, ratio: f32, pinch: f32) {
        let free = self.key_held || self.sost || self.no_damper;
        let target = if free { 0.0 } else { (1.0 - lift).powf(5.6) * (1.0 - 0.85 * self.leak) + self.g_over };
        self.g_over *= 0.9965;
        self.g_damp += self.damp_slew * (target.min(1.0) - self.g_damp);
        let g = if self.g_damp < 1e-5 { 0.0 } else { self.g_damp };
        if g != self.g_last || pinch != self.pinch_last {
            for i in 0..self.k {
                self.dmp[i] = 1.0 - g * (1.0 - self.dfull[i]);
            }
            if pinch > 0.0 {
                // A finger at mid-string kills the partials that move there.
                for i in (0..self.k).step_by(2) {
                    self.dmp[i] *= 1.0 - 0.004 * pinch;
                }
            }
            self.g_last = g;
            self.pinch_last = pinch;
        }
        if ratio != self.ratio {
            self.ratio = ratio;
            self.set_rotation();
        }
        if !self.ham.active {
            while self.kact > 4 {
                let i = self.kact - 1;
                let en: f32 = (0..3).map(|s| self.re[s][i] * self.re[s][i] + self.im[s][i] * self.im[s][i]).sum();
                let gg = self.al[i] * self.al[i] + self.bl[i] * self.bl[i] + self.ar[i] * self.ar[i] + self.br[i] * self.br[i];
                if en * gg > 1e-15 {
                    break;
                }
                for s in 0..3 {
                    self.re[s][i] = 0.0;
                    self.im[s][i] = 0.0;
                }
                self.kact -= 1;
            }
            if !self.key_held && !self.sost && self.env < 2e-7 {
                self.active = false;
            }
        }
    }

    /// One sample. `xbus` is last sample's bridge force of the whole instrument (N).
    /// Returns [left, right, own bridge force, hammer force].
    #[inline]
    fn tick(&mut self, xbus: f32) -> [f32; 4] {
        let k = self.kact;
        let xext = xbus - self.own;
        let (wr, we) = (self.wr, self.we);
        let Self { re, im, e, sn, sr, si, xi, .. } = self;
        let (sr, si, xi) = (&mut sr[..k], &mut si[..k], &mut xi[..k]);
        {
            let (r0, r1, r2) = (&re[0][..k], &re[1][..k], &re[2][..k]);
            let (i0, i1, i2) = (&im[0][..k], &im[1][..k], &im[2][..k]);
            for i in 0..k {
                sr[i] = wr[0] * r0[i] + wr[1] * r1[i] + wr[2] * r2[i];
                si[i] = wr[0] * i0[i] + wr[1] * i1[i] + wr[2] * i2[i];
            }
        }
        let mut f = 0.0f32;
        if self.ham.active {
            let (hy, hv) = (&self.hy[..k], &self.hv[..k]);
            let (mut y, mut v) = (0.0f32, 0.0f32);
            for i in 0..k {
                y += hy[i] * si[i];
                v += hv[i] * sr[i];
            }
            f = self.ham.step((y * self.inv_ns) as f64, (v * self.inv_ns) as f64) as f32;
            self.ham_age += 1;
            if self.ham_age > 2400 {
                self.ham.active = false;
            }
        }
        let (mut l, mut r, mut bus, mut t2) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        {
            let (al, bl, ar, br) = (&self.al[..k], &self.bl[..k], &self.ar[..k], &self.br[..k]);
            let (gb, ph2, ph11) = (&self.gb[..k], &self.ph2[..k], &self.ph11[..k]);
            for i in 1..k {
                l += al[i] * sr[i] + bl[i] * si[i];
                r += ar[i] * sr[i] + br[i] * si[i];
            }
            let rg = self.ring;
            l = rg[1] * l + rg[0] * (al[0] * sr[0] + bl[0] * si[0]);
            r = rg[1] * r + rg[0] * (ar[0] * sr[0] + br[0] * si[0]);
            self.ring = [rg[0] + self.ring_c[0] * (1.0 - rg[0]), rg[1] + self.ring_c[1] * (1.0 - rg[1])];
            for i in 0..k {
                bus += gb[i] * si[i];
                // Sum-frequency parts only (Re z^2, Re z_k z_k+1): no swell, no difference tones.
                t2 += ph2[i] * (sr[i] * sr[i] - si[i] * si[i]);
            }
            for i in 0..k - 1 {
                t2 += ph11[i] * (sr[i] * sr[i + 1] - si[i] * si[i + 1]);
            }
        }
        {
            let (gin, gsy, kap) = (&self.gin[..k], &self.gsy[..k], &self.kap[..k]);
            let fper = f * self.inv_ns;
            for i in 0..k {
                xi[i] = gin[i] * fper + gsy[i] * xext;
                sr[i] *= -kap[i];
                si[i] *= -kap[i];
            }
        }
        let dmp = &self.dmp[..k];
        for s in 0..self.nslot {
            let (re, im, e, sn) = (&mut re[s][..k], &mut im[s][..k], &e[s][..k], &sn[s][..k]);
            let (a, b) = (wr[s], we[s]);
            for i in 0..k {
                // Bridge loss first, then rotate: stable for any partial frequency.
                let (x, y) = (re[i] + a * sr[i], im[i] + a * si[i]);
                let nr = x - (e[i] * x + sn[i] * y) + b * xi[i];
                let ni = y - (e[i] * y - sn[i] * x);
                re[i] = nr * dmp[i];
                im[i] = ni * dmp[i];
            }
        }
        // Phantom partials and the longitudinal mode they ring.
        // Two high-pass stages: the difference tones (f1 and below) are far under the longitudinal
        // resonance and do not radiate.
        let p1 = t2 - self.q_dc;
        self.q_dc += self.q_hp * p1;
        let ph = p1 - self.q_dc2;
        self.q_dc2 += self.q_hp * ph;
        let lo = self.long[0] * ph + self.long[1] * self.long[3] - self.long[2] * self.long[4];
        self.long[4] = self.long[3];
        self.long[3] = lo;
        self.bloom += self.bloom_c * (1.0 - self.bloom);
        let q = self.q_gain * (1.0 + self.bloom_e * self.bloom) * (ph + lo);
        l += q;
        r += q;
        if self.gdu != 0.0 {
            let x = self.gdu * bus;
            for d in &mut self.dup {
                let (a, b) = (d[0], d[1]);
                d[0] = (a - (d[2] * a + d[3] * b) + x) * dmp[0];
                d[1] = (b - (d[2] * b - d[3] * a)) * dmp[0];
                l += d[4] * b;
                r += d[5] * b;
            }
        }
        if self.buzz > 0.0 {
            // Something loose rattles against the board once the bridge moves far enough.
            let c = (bus.abs() - self.buzz_thr).max(0.0).min(self.buzz_thr) * bus.signum();
            let b = self.buzz * 0.005 * (c - self.buzz_prev) * (self.al[0].abs() + self.bl[0].abs()) / self.gb[0];
            self.buzz_prev = c;
            l += b * 40.0;
            r += b * 40.0;
        }
        self.own = bus;
        self.env = (l.abs() + r.abs()).max(self.env * 0.9995);
        self.tick_n = self.tick_n.wrapping_add(1);
        [l, r, bus, f]
    }
}

// ---------------------------------------------------------------------------
// Open harp: what all the undamped strings do together when the pedal is down.
// ---------------------------------------------------------------------------

const HARP_MS: [f64; 8] = [31.3, 37.1, 43.7, 50.3, 57.9, 64.1, 71.9, 79.3];

struct Harp {
    d: [DelayLine; 8],
    lp: [OnePole; 8],
    len: [f64; 8],
    g: [f64; 8],
    lift: f64,
}

impl Harp {
    fn new(fs: f64) -> Self {
        let mut lp = [OnePole::new(); 8];
        for l in &mut lp {
            l.set_cutoff(fs, 5200.0);
        }
        let len = HARP_MS.map(|ms| (ms * 1e-3 * fs).round());
        let mut h = Self { d: std::array::from_fn(|i| DelayLine::new(len[i] as usize + 8)), lp, len, g: [0.0; 8], lift: -1.0 };
        h.set_lift(fs, 0.0);
        h
    }

    fn set_lift(&mut self, fs: f64, lift: f64) {
        if (lift - self.lift).abs() < 1e-4 {
            return;
        }
        self.lift = lift;
        // Pedal up, only the damperless top strings and the string ends ring on.
        let t60 = 1.2 + 8.0 * lift * lift;
        for i in 0..8 {
            self.g[i] = 10f64.powf(-3.0 * self.len[i] / (fs * t60));
        }
    }

    #[inline]
    fn tick(&mut self, x: f64) -> (f64, f64) {
        let mut o = [0.0; 8];
        let mut sum = 0.0;
        for i in 0..8 {
            o[i] = self.lp[i].process(self.d[i].read_linear(self.len[i])) * self.g[i];
            sum += o[i];
        }
        let fb = 0.25 * sum;
        for i in 0..8 {
            self.d[i].write(x + o[i] - fb);
        }
        (o[0] - o[2] + o[4] - o[6], o[1] - o[3] + o[5] - o[7])
    }

    fn reset(&mut self) {
        for d in &mut self.d {
            d.clear();
        }
        for l in &mut self.lp {
            l.reset();
        }
    }
}

// ---------------------------------------------------------------------------
// Electric pianos: a struck tine (Rhodes) or reed (Wurlitzer) as six bar modes, read by a
// magnetic or electrostatic pickup whose nonlinearity makes the bark.
// ---------------------------------------------------------------------------

struct EpVoice {
    active: bool,
    note: u8,
    key_held: bool,
    age: u64,
    w: [f64; 6],
    re: [f64; 6],
    im: [f64; 6],
    cos_w: [f64; 6],
    sin_w: [f64; 6],
    d_open: [f64; 6],
    d_damp: [f64; 6],
    dc: DcBlocker,
    mech_env: f64,
    mech_lp: Biquad,
    pan: (f64, f64),
    ratio: f64,
    gap: f64,
    env: f64,
    tick_n: u32,
}

impl EpVoice {
    fn new(fs: f64) -> Self {
        Self {
            active: false, note: 60, key_held: false, age: 0, w: [0.0; 6], re: [0.0; 6], im: [0.0; 6], cos_w: [1.0; 6],
            sin_w: [0.0; 6], d_open: [0.999; 6], d_damp: [0.98; 6], dc: DcBlocker::new(fs, 18.0), mech_env: 0.0,
            mech_lp: Biquad::lowpass(fs, 140.0, 0.9), pan: (0.707, 0.707), ratio: 1.0, gap: 0.0, env: 0.0, tick_n: 0,
        }
    }

    fn set_rotation(&mut self) {
        for i in 0..6 {
            let (s, c) = (self.w[i] * self.ratio).min(3.0).sin_cos();
            self.cos_w[i] = c;
            self.sin_w[i] = s;
        }
    }

    fn trigger(&mut self, fs: f64, note: u8, vel: f64, f0: f64, p: &PianoParams, wear: &Wear, restrike: bool) {
        if !restrike {
            self.re = [0.0; 6];
            self.im = [0.0; 6];
            self.dc.reset();
        }
        let m = note as f64;
        let n = note as u32;
        let t_scale = 2.0_f64.powf(-(m - 60.0) / 30.0) * p.mul(C::Impedance, 1.5);
        // Worn: bent tines, tired grommets, pickups knocked out of line.
        let (lt, lx, ll) = (wear.level(W::Tuning), wear.level(W::Exciter), wear.level(W::Loss));
        let over = 1.0 + 0.004 * lt * wear.part(n, 21);
        let dead = 1.0 - 0.7 * wear.fault(n, 22, W::Loss, 0.15) - 0.3 * ll * wear.part(n, 23).abs();
        self.gap = 0.35 * lx * wear.part(n, 24);
        let table: [(f64, f64, f64, f64); 6] = if p.kind == PianoKind::Rhodes {
            [(1.000, 5.8, 1.00, 1.0), (2.002, 2.6, 0.14, 1.4), (3.012, 1.2, 0.06, 1.7), (6.267, 0.24, 0.42, 2.1), (17.55, 0.06, 0.18, 2.5), (10.82, 0.022, 0.12, 2.0)]
        } else {
            [(1.000, 3.4, 1.00, 1.0), (2.000, 1.9, 0.26, 1.35), (3.004, 0.95, 0.14, 1.65), (6.180, 0.11, 0.22, 2.0), (16.90, 0.03, 0.09, 2.3), (4.520, 0.04, 0.08, 1.8)]
        };
        let tip = 0.15 + 0.85 * p.v(C::Voicing);
        let v = vel.powf(p.mul(C::Dynamics, 1.0));
        for (i, &(ratio, t60_c4, amp_base, v_exp)) in table.iter().enumerate() {
            let hz = f0 * ratio * if i >= 3 { over } else { 1.0 };
            if hz >= fs * 0.45 {
                self.re[i] = 0.0;
                self.im[i] = 0.0;
                self.d_open[i] = 0.0;
                self.d_damp[i] = 0.0;
                self.w[i] = 0.0;
                continue;
            }
            self.w[i] = TWO_PI * hz / fs;
            let t_open = (t60_c4 * t_scale * dead).max(0.015);
            let t_damp = ((0.075 * t_scale).clamp(0.025, 0.12) * p.mul(C::DampDur, 2.0)).max(0.012);
            self.d_open[i] = (-6.90775527898 / (t_open * fs)).exp();
            self.d_damp[i] = (-6.90775527898 / (t_damp * fs)).exp();
            self.re[i] += amp_base * v.powf(v_exp) * 0.55 * if i >= 3 { tip } else { 1.0 };
        }
        self.set_rotation();
    }

    #[inline]
    fn process(&mut self, d_eff: f64, p: &PianoParams, n_pink: f64) -> f64 {
        let mut y = 0.0;
        for i in 0..6 {
            let r = self.d_open[i] * (1.0 - d_eff) + self.d_damp[i] * d_eff;
            let nr = r * (self.cos_w[i] * self.re[i] - self.sin_w[i] * self.im[i]);
            let ni = r * (self.sin_w[i] * self.re[i] + self.cos_w[i] * self.im[i]);
            self.re[i] = nr;
            self.im[i] = ni;
            y += ni;
        }
        let bark = (p.v(C::Bark) + self.gap).clamp(0.0, 1.0);
        let pos = 2.0 * p.v(C::PickupPos);
        let sig = if p.kind == PianoKind::Rhodes {
            // Tine offset from the pole piece: on axis gives the octave, off axis the fundamental.
            let b = (0.28 + 0.48 * bark) * pos;
            let a = 0.8 + 3.2 * bark;
            let u = (y + b) / (1.0 + a * (y + b) * (y + b)) - b / (1.0 + a * b * b);
            self.dc.process(u) * 1.45
        } else {
            let k = ((0.26 + 0.30 * bark) * pos).min(0.9);
            let g_drv = 1.2 + 2.4 * bark;
            let u_cap = y / (1.0 - k * (1.4 * y).tanh());
            (g_drv * self.dc.process(u_cap)).tanh() * 0.72
        };
        let mech = self.mech_lp.process(n_pink) * self.mech_env * 0.18;
        self.mech_env *= 0.996;
        let out = sig + mech;
        self.env = self.env * 0.9992 + out.abs() * 0.0008;
        self.tick_n = self.tick_n.wrapping_add(1);
        if !self.key_held && self.env < 1e-6 {
            self.active = false;
        }
        out
    }
}

// ---------------------------------------------------------------------------
// The instrument
// ---------------------------------------------------------------------------

pub struct PianoSynth {
    fs: f64,
    pub params: PianoParams,
    voices: Vec<Voice>,
    ep: Vec<EpVoice>,
    voice_age: u64,
    board: Box<Board>,
    board_kind: PianoKind,
    harp: Harp,
    ambience: StageAmbience,
    dc_l: DcBlocker,
    dc_r: DcBlocker,
    noise: PinkNoise,
    rng: Rng,
    seed: u64,
    wear: Wear,
    micro: [f64; 12],
    bend: f64,
    bend_range: f64,
    note_bend: [f32; 128],
    pressure: [f32; 128],
    chan_pressure: f32,
    timbre: [f32; 128],
    sostenuto: bool,
    pedal_up: bool,
    lift: f32,
    bus: f32,
    thud: f32,
    hn_env: f32,
    hn_bp: Biquad,
    dn_env: f32,
    dn_lp: Biquad,
    whoosh: f32,
    vol: f64,
    ep_coil_l: Biquad,
    ep_coil_r: Biquad,
    ep_eq_l: Biquad,
    ep_eq_r: Biquad,
    ep_hp_l: Biquad,
    ep_hp_r: Biquad,
    ep_bright: f64,
    trem_phase: f64,
}

fn hidden(kind: PianoKind, i: usize) -> bool {
    if kind.is_electric() {
        EP_HIDE.iter().any(|&c| c as usize == i)
            || [C::HardP, C::HardMf, C::HardF, C::Strike, C::KeyRelNoise, C::DampNoise, C::Pinch, C::FeltMute, C::HammerNoise]
                .iter()
                .any(|&c| c as usize == i)
    } else {
        i >= C::Bark as usize
    }
}

fn table(kind: PianoKind) -> &'static [ControlSpec] {
    use std::sync::OnceLock;
    static T: OnceLock<[Vec<ControlSpec>; 2]> = OnceLock::new();
    let t = T.get_or_init(|| {
        [PianoKind::ConcertGrand, PianoKind::Rhodes]
            .map(|k| CONTROLS.iter().enumerate().filter(|(i, _)| !hidden(k, *i)).map(|(_, c)| *c).collect())
    });
    &t[kind.is_electric() as usize]
}

impl PianoSynth {
    pub fn new(kind: PianoKind, fs: f64, max_voices: usize, seed: u64) -> Self {
        let n = max_voices.clamp(4, 64);
        let el = kind.is_electric();
        let _ = table(kind);
        let mut s = Self {
            fs,
            params: PianoParams::for_kind(kind),
            voices: (0..if el { 0 } else { n }).map(|_| Voice::new()).collect(),
            ep: (0..if el { n } else { 0 }).map(|_| EpVoice::new(fs)).collect(),
            voice_age: 0,
            board: Box::new(Board::new(fs, scale_of(kind).board_f, scale_of(kind).t(95, 0.0) as u64)),
            board_kind: kind,
            harp: Harp::new(fs),
            ambience: StageAmbience::new(fs),
            dc_l: DcBlocker::new(fs, 12.0),
            dc_r: DcBlocker::new(fs, 12.0),
            noise: PinkNoise::new(seed),
            rng: Rng::new(seed ^ 0x9E37_79B9),
            seed,
            wear: Wear::default(),
            micro: [0.0; 12],
            bend: 0.0,
            bend_range: 2.0,
            note_bend: [0.0; 128],
            pressure: [0.0; 128],
            chan_pressure: 0.0,
            timbre: [0.5; 128],
            sostenuto: false,
            pedal_up: false,
            lift: 0.0,
            bus: 0.0,
            thud: 0.0,
            hn_env: 0.0,
            hn_bp: Biquad::bandpass_peak(fs, 2600.0, 0.7),
            dn_env: 0.0,
            dn_lp: Biquad::lowpass(fs, 600.0, 0.7),
            whoosh: 0.0,
            vol: 1.0,
            ep_coil_l: Biquad::bypass(),
            ep_coil_r: Biquad::bypass(),
            ep_eq_l: Biquad::bypass(),
            ep_eq_r: Biquad::bypass(),
            ep_hp_l: Biquad::highpass(fs, 95.0, 0.707),
            ep_hp_r: Biquad::highpass(fs, 95.0, 0.707),
            ep_bright: -1.0,
            trem_phase: 0.0,
        };
        s.update_stage();
        s
    }

    /// Switch model. Voices are sized at construction, so acoustic <-> electric needs a new synth.
    pub fn set_kind(&mut self, kind: PianoKind) {
        if kind.is_electric() != self.params.kind.is_electric() {
            let v = self.voices.len().max(self.ep.len());
            *self = Self::new(kind, self.fs, v, self.seed);
            return;
        }
        self.params = PianoParams::for_kind(kind);
        self.panic();
        self.update_stage();
    }

    pub fn params_mut(&mut self) -> &mut PianoParams {
        &mut self.params
    }

    fn update_stage(&mut self) {
        let k = self.params.kind;
        if k != self.board_kind && !k.is_electric() {
            *self.board = Board::new(self.fs, scale_of(k).board_f, scale_of(k).t(95, 0.0) as u64);
            self.board_kind = k;
        }
        let b = self.params.v(C::Bright);
        if k.is_electric() && b != self.ep_bright {
            self.ep_bright = b;
            let m = 2f64.powf(2.5 * (b - 1.0));
            let (lp, eq) = if k == PianoKind::Rhodes {
                (Biquad::lowpass(self.fs, 3100.0 * m, 1.35), Biquad::peaking(self.fs, 220.0, 0.8, 3.0))
            } else {
                (Biquad::lowpass(self.fs, 3700.0 * m, 0.85), Biquad::peaking(self.fs, 880.0, 1.1, 4.5))
            };
            self.ep_coil_l.set_coeffs_from(lp);
            self.ep_coil_r.set_coeffs_from(lp);
            self.ep_eq_l.set_coeffs_from(eq);
            self.ep_eq_r.set_coeffs_from(eq);
        }
    }

    fn lift_target(&self) -> f32 {
        ((self.params.v(C::Sustain) - 0.1) / 0.8).clamp(0.0, 1.0) as f32
    }

    fn ratio(&self, note: u8) -> f32 {
        let st = self.bend + self.note_bend[note as usize & 127] as f64;
        if st == 0.0 { 1.0 } else { 2f64.powf(st / 12.0) as f32 }
    }

    pub fn note_on(&mut self, note: u8, velocity: u8) {
        let sc = scale_of(self.params.kind);
        if velocity == 0 {
            self.note_off(note);
            return;
        }
        let note = note & 127;
        let vel = (velocity as f64 / 127.0).clamp(0.005, 1.0);
        self.voice_age = self.voice_age.wrapping_add(1);
        let age = self.voice_age;
        let ratio = self.ratio(note);
        if self.params.kind.is_electric() {
            let p = self.params;
            let n = note as u32;
            let cents = 14.0 * self.wear.level(W::Tuning) * self.wear.part_gauss(n, 20) + self.micro[note as usize % 12];
            let f0 = midi_to_hz(note as f64 + cents / 100.0) * p.tuning_hz / 440.0;
            let i = pick(self.ep.iter().map(|v| (v.active, v.note, v.key_held, v.env, v.age)), note, age);
            let v = &mut self.ep[i];
            let restrike = v.active && v.note == note;
            v.active = true;
            v.note = note;
            v.key_held = true;
            v.age = age;
            v.ratio = ratio as f64;
            let pan = ((note as f64 - 60.0) / 48.0).clamp(-0.72, 0.72);
            let ang = (pan + 1.0) * 0.25 * std::f64::consts::PI;
            v.pan = (ang.cos(), ang.sin());
            v.trigger(self.fs, note, vel, f0, &p, &self.wear, restrike);
            v.mech_env = vel * if p.kind == PianoKind::Wurlitzer { 16.0 } else { 5.0 } * p.mul(C::KeyNoise, 2.0) * (1.0 + 3.0 * self.wear.level(W::Noise));
            v.env = v.env.max(0.15 * vel);
            return;
        }
        let x = Ctx {
            fs: self.fs,
            p: &self.params,
            sc,
            wear: self.wear,
            seed: self.seed,
            board: &self.board,
            micro: &self.micro,
            una: self.params.v(C::UnaCorda),
            timbre: self.timbre[note as usize] as f64,
        };
        let i = pick(self.voices.iter().map(|v| (v.active, v.note, v.key_held, v.env as f64, v.age)), note, age);
        let v = &mut self.voices[i];
        if !(v.active && v.note == note) {
            v.clear();
            v.design(&x, note, ratio);
            if velocity > 2 {
                v.ring = [0.0; 2];
            }
            v.sost = false;
            v.tick_n = 0;
        }
        v.active = true;
        v.key_held = true;
        v.age = age;
        v.env = v.env.max(1e-3);
        // A key pressed too slowly to throw the hammer only lifts its damper.
        if velocity > 2 {
            let v0 = v.strike(&x, vel);
            let p = &self.params;
            let felt = p.v(C::FeltMute);
            let nz = 1.0 + 2.0 * self.wear.level(W::Noise);
            self.thud += (sc.t(70, 0.002) * sc.knock * (v0 / 3.0).powf(1.3) * p.mul(C::KeyNoise, 2.0) * v.w_knock * (1.0 + felt)) as f32;
            self.hn_env += (sc.t(71, 0.004) * v0 * p.mul(C::HammerNoise, 2.5) * nz * (1.0 + 2.0 * felt)) as f32;
        }
    }

    pub fn note_off(&mut self, note: u8) {
        self.release(note, 0.5);
    }

    fn release(&mut self, note: u8, rel: f64) {
        let sc = scale_of(self.params.kind);
        let p = self.params;
        let lift = self.lift_target();
        let nz = 1.0 + 2.0 * self.wear.level(W::Noise);
        for v in &mut self.ep {
            if v.active && v.note == note {
                v.key_held = false;
            }
        }
        for v in &mut self.voices {
            if v.active && v.note == note && v.key_held {
                v.key_held = false;
                let tau = 0.010 * p.mul(C::DampDur, 2.0) * (1.6 - 1.2 * rel);
                v.damp_slew = (1.0 - (-(CTRL as f64) / (self.fs * tau)).exp()) as f32;
                self.thud += (sc.t(72, 0.0006) * p.mul(C::KeyRelNoise, 2.5) * (0.4 + rel) * nz) as f32;
                if !v.sost && !v.no_damper {
                    // A damper dropped onto a half-raised rail bounces into the string before it settles.
                    v.g_over = sc.t(73, 0.5) as f32 * 4.0 * lift * (1.0 - lift);
                    if lift < 0.9 {
                        let bass = 1.0 + (60.0 - note as f64).max(0.0) / 20.0;
                        self.dn_env += (sc.t(74, 0.0002) * p.mul(C::DampNoise, 2.5) * bass * nz * (1.0 - lift as f64)) as f32;
                    }
                }
            }
        }
    }

    fn set(&mut self, i: C, v: f64) {
        let sc = scale_of(self.params.kind);
        let v = v.clamp(0.0, 1.0);
        self.params.c[i as usize] = v;
        match i {
            C::Condition => self.wear.amount = v,
            C::Sostenuto => {
                let down = v >= 0.5;
                if down && !self.sostenuto {
                    for vo in &mut self.voices {
                        vo.sost = vo.active && vo.key_held;
                    }
                } else if !down {
                    for vo in &mut self.voices {
                        vo.sost = false;
                    }
                }
                self.sostenuto = down;
            }
            C::Sustain if !self.params.kind.is_electric() => {
                // Pedal noise: dampers leaving or landing on every string, and the trapwork.
                let up = if self.pedal_up { v > 0.2 } else { v > 0.3 };
                if up != self.pedal_up {
                    self.pedal_up = up;
                    let m = self.params.mul(C::PedalNoise, 2.5) * (1.0 + 3.0 * self.wear.level(W::Noise));
                    self.thud += (sc.t(75, 0.0012) * m) as f32;
                    if up {
                        self.whoosh += (sc.t(76, 0.004) * m) as f32;
                    } else {
                        self.dn_env += (sc.t(77, 0.0003) * m) as f32;
                    }
                }
            }
            _ => {}
        }
    }

    pub fn control_change(&mut self, cc: u8, value: u8) {
        let v = value as f64 / 127.0;
        if cc == 120 || cc == 123 {
            self.panic();
            return;
        }
        let k = self.params.kind;
        if let Some(i) = CONTROLS.iter().position(|c| c.cc == Some(cc)) {
            if !hidden(k, i) {
                self.set_idx(i, if cc == 66 { (value >= 64) as u8 as f64 } else { v });
            }
        }
    }

    fn set_idx(&mut self, i: usize, v: f64) {
        self.set(CIDX[i], v);
    }

    pub fn panic(&mut self) {
        self.params.c[C::Sustain as usize] = 0.0;
        self.params.c[C::Sostenuto as usize] = 0.0;
        self.params.c[C::UnaCorda as usize] = 0.0;
        self.sostenuto = false;
        self.pedal_up = false;
        self.bus = 0.0;
        self.thud = 0.0;
        self.hn_env = 0.0;
        self.dn_env = 0.0;
        self.whoosh = 0.0;
        self.harp.reset();
        self.board.reset();
        for v in &mut self.voices {
            v.active = false;
            v.key_held = false;
            v.sost = false;
            v.clear();
        }
        for v in &mut self.ep {
            v.active = false;
            v.key_held = false;
            v.re = [0.0; 6];
            v.im = [0.0; 6];
        }
    }

    pub fn render_stereo(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let len = out_l.len().min(out_r.len());
        self.update_stage();
        let p = self.params;
        let sc = scale_of(p.kind);
        let rev = p.v(C::Reverb);
        let (room, damp, spread) = match p.kind {
            PianoKind::ConcertGrand | PianoKind::DreamEp => (0.88, 0.44, 0.80),
            PianoKind::Fortepiano => (0.78, 0.46, 0.78),
            PianoKind::Rhodes => (0.75, 0.45, 0.90),
            _ => (0.64, 0.50, 0.72),
        };
        self.ambience.amount += 0.05 * (rev * sc.t(80, 0.9) - self.ambience.amount);
        self.ambience.room_size = room;
        self.ambience.damping = damp;
        self.ambience.mic_spread = spread;
        self.ambience.update();
        let vol_t = (p.v(C::Volume) / 0.75).powi(2);
        let lift_t = self.lift_target();
        let pinch = p.v(C::Pinch) as f32;
        let electric = p.kind.is_electric();
        let (kf, bank_g, harp_in, harp_out) = (sc.t(81, 3e-5) as f32, sc.t(82, 1.0) as f32 * sc.knock as f32, sc.t(83, 1.0), sc.t(84, 4e-4) * p.mul(C::Symp, 2.0));
        let hfloor = sc.t(86, 0.12);
        let trem_rate = 0.5 + 10.0 * p.v(C::TremRate);
        let trem = p.v(C::TremDepth);
        let mut prev_wn = 0.0f64;

        for i in 0..len {
            self.vol += 0.002 * (vol_t - self.vol);
            let (l, r);
            if electric {
                let n_pink = self.noise.next();
                let d_ped = (1.0 - ((p.v(C::Sustain) - 0.12) / 0.76).clamp(0.0, 1.0)).powf(1.35);
                let (mut sl, mut sr) = (0.0, 0.0);
                for k in 0..self.ep.len() {
                    if !self.ep[k].active {
                        continue;
                    }
                    if self.ep[k].tick_n % CTRL == 0 {
                        let ratio = self.ratio(self.ep[k].note) as f64;
                        if ratio != self.ep[k].ratio {
                            self.ep[k].ratio = ratio;
                            self.ep[k].set_rotation();
                        }
                    }
                    let v = &mut self.ep[k];
                    let o = v.process(if v.key_held { 0.0 } else { d_ped }, &p, n_pink);
                    sl += o * v.pan.0;
                    sr += o * v.pan.1;
                }
                let mut el = self.ep_eq_l.process(self.ep_coil_l.process(sl));
                let mut er = self.ep_eq_r.process(self.ep_coil_r.process(sr));
                if p.kind == PianoKind::Wurlitzer {
                    el = self.ep_hp_l.process(el);
                    er = self.ep_hp_r.process(er);
                }
                self.trem_phase += TWO_PI * trem_rate / self.fs;
                if self.trem_phase >= TWO_PI {
                    self.trem_phase -= TWO_PI;
                }
                let s = self.trem_phase.sin();
                let (gl, gr) = if p.kind == PianoKind::Rhodes {
                    (1.0 - trem * 0.5 * (1.0 + s), 1.0 - trem * 0.5 * (1.0 - s))
                } else {
                    (1.0 - trem * 0.5 * (1.0 + s), 1.0 - trem * 0.5 * (1.0 + s))
                };
                l = el * gl;
                r = er * gr;
            } else {
                self.lift += 0.004 * (lift_t - self.lift);
                let lift = self.lift;
                let xb = self.bus;
                let (mut sl, mut sr, mut bus, mut force) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for k in 0..self.voices.len() {
                    if !self.voices[k].active {
                        continue;
                    }
                    if self.voices[k].tick_n % CTRL == 0 {
                        let n = self.voices[k].note;
                        let ratio = self.ratio(n);
                        let pr = pinch.max(self.chan_pressure).max(self.pressure[n as usize]);
                        self.voices[k].ctrl(lift, ratio, pr);
                        if !self.voices[k].active {
                            continue;
                        }
                    }
                    let o = self.voices[k].tick(xb);
                    sl += o[0];
                    sr += o[1];
                    bus += o[2];
                    force += o[3];
                }
                self.bus = bus;
                let wn = self.rng.next_bipolar();
                let wn_hp = wn - prev_wn;
                prev_wn = wn;
                let hn = self.hn_bp.process(wn * self.hn_env as f64);
                let hn_air = if p.kind == PianoKind::ConcertGrand { wn_hp * self.hn_env as f64 * 0.115 } else { 0.0 };
                let dn = self.dn_lp.process(wn * self.dn_env as f64);
                self.hn_env *= 0.9965;
                self.dn_env *= 0.9993;
                let (bl, br) = self.board.tick(force * kf + self.thud + (dn + 0.3 * hn) as f32 + 1e-20);
                self.thud = 0.0;
                if i & 15 == 0 {
                    self.harp.set_lift(self.fs, lift as f64);
                }
                let (hl, hr) = self.harp.tick(harp_in * (hfloor + (1.0 - hfloor) * lift as f64) * bus as f64 + wn * self.whoosh as f64);
                self.whoosh *= 0.9996;
                l = (sl + bank_g * bl) as f64 + harp_out * hl + hn * 0.7 + hn_air;
                r = (sr + bank_g * br) as f64 + harp_out * hr + hn * 0.5 + hn_air * 0.85;
            }
            let (al, ar) = self.ambience.process_stereo(l * self.vol, r * self.vol);
            out_l[i] = soft_limit(self.dc_l.process(al) as f32);
            out_r[i] = soft_limit(self.dc_r.process(ar) as f32);
        }
    }
}

/// Voice for a new note: the one already sounding it, a free one, else the quietest released.
fn pick(it: impl Iterator<Item = (bool, u8, bool, f64, u64)>, note: u8, age: u64) -> usize {
    let (mut free, mut best, mut score) = (None, 0usize, f64::INFINITY);
    for (i, (active, n, held, env, a)) in it.enumerate() {
        if active && n == note {
            return i;
        }
        if !active {
            free = free.or(Some(i));
        }
        let s = if !held { env } else { 10.0 + a as f64 / age.max(1) as f64 };
        if s < score {
            score = s;
            best = i;
        }
    }
    free.unwrap_or(best)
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

impl PmsInstrument for PianoSynth {
    fn note_on(&mut self, note: u8, velocity: u8) {
        PianoSynth::note_on(self, note, velocity);
    }
    fn note_off(&mut self, note: u8) {
        PianoSynth::note_off(self, note);
    }
    fn note_off_velocity(&mut self, note: u8, velocity: u8) {
        self.release(note, velocity as f64 / 127.0);
    }
    fn control_change(&mut self, cc: u8, value: u8) {
        PianoSynth::control_change(self, cc, value);
    }
    fn pitch_bend(&mut self, value_14bit: u16) {
        self.bend = (value_14bit as f64 - 8192.0) / 8192.0 * self.bend_range;
    }
    fn set_bend_range(&mut self, semitones: f64) {
        self.bend_range = semitones;
    }
    /// Pressure is a finger laid on the string at its midpoint (pinch harmonic).
    fn channel_pressure(&mut self, v: f64) {
        self.chan_pressure = v as f32;
    }
    fn poly_pressure(&mut self, note: u8, v: f64) {
        self.pressure[note as usize & 127] = v as f32;
    }
    fn note_bend(&mut self, note: u8, semitones: f64) {
        self.note_bend[note as usize & 127] = semitones as f32;
    }
    /// Per-note hammer hardness for the next strike.
    fn note_timbre(&mut self, note: u8, v: f64) {
        self.timbre[note as usize & 127] = v as f32;
    }
    fn controls(&self) -> &'static [ControlSpec] {
        table(self.params.kind)
    }
    fn set_control(&mut self, id: &str, norm: f64) -> bool {
        match CONTROLS.iter().position(|c| c.id == id) {
            Some(i) if !hidden(self.params.kind, i) => {
                self.set_idx(i, norm);
                true
            }
            _ => false,
        }
    }
    fn get_control(&self, id: &str) -> Option<f64> {
        let i = CONTROLS.iter().position(|c| c.id == id)?;
        if hidden(self.params.kind, i) {
            return None;
        }
        Some(if i == C::Condition as usize { self.wear.amount } else { self.params.c[i] })
    }
    fn set_wear(&mut self, wear: Wear) {
        self.wear = wear;
    }
    fn wear(&self) -> Wear {
        self.wear
    }
    fn set_tuning_hz(&mut self, a4: f64) {
        self.params.tuning_hz = a4;
    }
    fn set_micro_tuning(&mut self, cents: [f64; 12]) {
        self.micro = cents;
    }
    fn panic(&mut self) {
        PianoSynth::panic(self);
    }
    fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        self.render_stereo(out_l, out_r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::suite::CATALOG;

    const FS: f64 = 48_000.0;
    const KINDS: [(&str, PianoKind); 6] = [
        ("concert_grand", PianoKind::ConcertGrand),
        ("felt_upright", PianoKind::FeltUpright),
        ("honky_tonk", PianoKind::HonkyTonk),
        ("fortepiano", PianoKind::Fortepiano),
        ("rhodes", PianoKind::Rhodes),
        ("wurlitzer", PianoKind::Wurlitzer),
    ];

    fn render(s: &mut PianoSynth, secs: f64) -> (Vec<f32>, Vec<f32>) {
        let n = (secs * FS) as usize;
        let (mut l, mut r) = (vec![0f32; n], vec![0f32; n]);
        for (a, b) in l.chunks_mut(64).zip(r.chunks_mut(64)) {
            s.render_stereo(a, b);
        }
        assert!(l.iter().chain(&r).all(|x| x.is_finite() && x.abs() < 1.0), "non-finite or clipped output");
        (l, r)
    }

    fn rms(x: &[f32]) -> f64 {
        (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len().max(1) as f64).sqrt()
    }

    /// Hann-windowed DFT magnitude at one frequency.
    fn mag(x: &[f32], f: f64) -> f64 {
        let w = TWO_PI * f / FS;
        let n = x.len() as f64;
        let (mut re, mut im) = (0.0, 0.0);
        for (i, v) in x.iter().enumerate() {
            let h = 0.5 - 0.5 * (TWO_PI * i as f64 / n).cos();
            re += h * *v as f64 * (w * i as f64).cos();
            im += h * *v as f64 * (w * i as f64).sin();
        }
        re.hypot(im) / n
    }

    /// Offset in cents of the spectral peak near `f`.
    fn cents_near(x: &[f32], f: f64) -> f64 {
        let best = (-60..=60).map(|c| (c, mag(x, f * 2f64.powf(c as f64 * 0.5 / 1200.0)))).fold((0, 0.0), |a, b| if b.1 > a.1 { b } else { a });
        best.0 as f64 * 0.5
    }

    fn clicks(m: &[f32]) -> usize {
        let d: Vec<f32> = m.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
        let mut avg = 0.0f32;
        let mut n = 0;
        for (i, &x) in d.iter().enumerate() {
            if i > 480 && x > 25.0 * avg && x > 0.02 {
                n += 1;
            }
            avg += (x - avg) / 480.0;
        }
        n
    }

    #[test]
    fn every_key_speaks_in_tune_at_pp_mf_ff() {
        for (id, kind) in KINDS {
            let def = CATALOG.iter().find(|d| d.id == id).unwrap();
            let stretch = match kind {
                PianoKind::FeltUpright => 0.75,
                PianoKind::Fortepiano => 0.3,
                PianoKind::Rhodes | PianoKind::Wurlitzer => 0.0,
                _ => 1.0,
            };
            for note in def.range.0..=def.range.1 {
                for vel in [30u8, 85, 122] {
                    let mut s = PianoSynth::new(kind, FS, 8, 7);
                    s.set_control("reverb", 0.0);
                    // Phantom partials sit a few cents under the real ones: keep them out of the reading.
                    s.set_control("quadratic_effect", 0.0);
                    s.note_on(note, vel);
                    let secs = if note < 48 { 1.0 } else { 0.4 };
                    let (l, r) = render(&mut s, secs);
                    let m: Vec<f32> = l.iter().zip(&r).map(|(a, b)| 0.5 * (a + b)).collect();
                    assert!(rms(&m[2400..]) > 3e-5, "{id} note {note} vel {vel} is silent: {}", rms(&m[2400..]));
                    if vel != 85 {
                        continue;
                    }
                    // Low strings radiate little fundamental: read the third partial there.
                    let b = inharmonicity_b(note, kind);
                    let k: f64 = if note < 48 && !kind.is_electric() { 3.0 } else { 1.0 };
                    let f1 = midi_to_hz(note as f64 + railsback_cents(note, stretch) / 100.0) * s.params.tuning_hz / 440.0;
                    let fk = k * f1 * ((1.0 + b * k * k) / (1.0 + b)).sqrt();
                    let c = cents_near(&m[2400..], fk);
                    // The unison is centred on the note; the peak may sit on any one of its strings,
                    // which a honky-tonk spreads on purpose.
                    let tol = 5.0 + if kind.is_electric() { 0.0 } else { 1.6 * scale_of(kind).detune };
                    assert!(c.abs() < tol, "{id} note {note}: partial {k} is {c} cents off");
                }
            }
        }
    }

    #[test]
    fn wear_zero_is_bit_identical_and_wear_is_deterministic() {
        for (_, kind) in KINDS {
            let take = |w: Option<Wear>| {
                let mut s = PianoSynth::new(kind, FS, 8, 5);
                if let Some(w) = w {
                    s.set_wear(w);
                }
                s.note_on(60, 90);
                s.note_on(43, 70);
                render(&mut s, 0.25).0
            };
            let mint = take(None);
            assert!(mint == take(Some(Wear::new(0.0, 99))), "{kind:?}: wear 0 changes the sound");
            let worn = take(Some(Wear::new(0.6, 3)));
            assert!(worn == take(Some(Wear::new(0.6, 3))), "{kind:?}: wear is not deterministic");
            assert!(worn != mint && worn != take(Some(Wear::new(0.6, 4))), "{kind:?}: wear or its seed does nothing");
        }
    }

    #[test]
    fn wear_statistics_follow_the_wornout_reference_and_move_smoothly() {
        // The captured Pianoteq "wornout" grand: nine notes 44..107 cents flat (mean -65, sd 20),
        // unison beats that need roughly 9 cents (1 sigma) between strings.
        let stats = |amount: f64, seed: u64| {
            let w = Wear::new(amount, seed);
            let c: Vec<f64> = (21..=108).map(|n| note_wear(&w, n, n < 41).cents).collect();
            let mean = c.iter().sum::<f64>() / c.len() as f64;
            let sd = (c.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / c.len() as f64).sqrt();
            let u: Vec<f64> = (41..=108).flat_map(|n| note_wear(&w, n, false).uni).collect();
            let usd = (u.iter().map(|x| x * x).sum::<f64>() / u.len() as f64).sqrt();
            (mean, sd, usd)
        };
        for seed in [1, 3, 18, 77] {
            let (mean, sd, usd) = stats(0.8, seed);
            assert!((-76.0..-52.0).contains(&mean) && (12.0..26.0).contains(&sd), "seed {seed}: mean {mean} sd {sd}");
            assert!((6.0..16.0).contains(&usd), "seed {seed}: unison spread {usd}");
            let (m3, s3, u3) = stats(0.3, seed);
            assert!((-16.0..-6.0).contains(&m3) && s3 < 6.0 && u3 < 4.0, "played-in: {m3} {s3} {u3}");
        }
        // Continuous from mint to wreck: no key jumps when the amount moves a little.
        let mut prev: Vec<f64> = vec![0.0; 88];
        for step in 0..=100 {
            let w = Wear::new(step as f64 / 100.0, 18);
            let now: Vec<f64> = (21..=108).map(|n| note_wear(&w, n, false).cents).collect();
            for (a, b) in prev.iter().zip(&now) {
                assert!((a - b).abs() < 4.5, "wear step {step}: tuning jumps {a} -> {b}");
            }
            prev = now;
        }
        let w = Wear::default();
        let nw = note_wear(&w, 60, false);
        assert!(nw.cents == 0.0 && nw.hard == 0.0 && nw.hf == 1.0 && nw.db == 1.0 && nw.buzz == 0.0 && nw.uni == [0.0; 3]);
    }

    #[test]
    fn default_control_positions_are_noops_and_every_id_resolves() {
        for (_, kind) in KINDS {
            let take = |touch: bool| {
                let mut s = PianoSynth::new(kind, FS, 8, 5);
                if touch {
                    for c in s.controls() {
                        let v = s.get_control(c.id).unwrap();
                        assert!(s.set_control(c.id, v) && (0.0..=1.0).contains(&v));
                    }
                }
                s.note_on(57, 80);
                render(&mut s, 0.2).0
            };
            assert!(take(false) == take(true), "{kind:?}: set(get) is not a no-op");
            let n = PianoSynth::new(kind, FS, 4, 1).controls().len();
            assert!(if kind.is_electric() { n >= 12 } else { n >= 36 }, "{kind:?}: {n} controls");
        }
    }

    #[test]
    fn ten_note_pedalled_chord_is_click_free_through_control_moves() {
        for (_, kind) in KINDS {
            let mut s = PianoSynth::new(kind, FS, 32, 5);
            s.control_change(64, 127);
            for (i, n) in [36u8, 43, 48, 52, 55, 60, 64, 67, 72, 76].into_iter().enumerate() {
                s.note_on(n, 70 + 5 * i as u8);
            }
            let mut m = Vec::new();
            for step in 0..60 {
                // Half pedal, bends, pressure and wear all move while the chord rings.
                s.control_change(64, 127 - step);
                s.pitch_bend(8192 + 30 * step as u16);
                s.channel_pressure(step as f64 / 120.0);
                s.set_wear(Wear::new(step as f64 / 60.0, 2));
                let (l, r) = render(&mut s, 0.05);
                m.extend(l.iter().zip(&r).map(|(a, b)| 0.5 * (a + b)));
            }
            assert_eq!(clicks(&m), 0, "{kind:?}: clicks");
        }
    }

    #[test]
    fn bend_micro_tuning_and_per_note_bend() {
        for kind in [PianoKind::ConcertGrand, PianoKind::Rhodes] {
            let f = 440.0;
            let pitch = |prep: &dyn Fn(&mut PianoSynth)| {
                let mut s = PianoSynth::new(kind, FS, 8, 5);
                s.set_control("reverb", 0.0);
                s.set_control("octave_stretch", 0.0);
                prep(&mut s);
                s.note_on(69, 90);
                let (l, _) = render(&mut s, 0.5);
                (-250..=250).map(|c| (c, mag(&l[4800..], f * 2f64.powf(c as f64 * 2.0 / 1200.0)))).fold((0, 0.0), |a, b| if b.1 > a.1 { b } else { a }).0 as f64 * 2.0
            };
            assert!(pitch(&|_| {}).abs() <= 4.0);
            assert!((pitch(&|s| PmsInstrument::pitch_bend(s, 16383)) - 200.0).abs() <= 6.0, "{kind:?} bend");
            assert!((pitch(&|s| s.note_bend(69, -3.0)) + 300.0).abs() <= 6.0, "{kind:?} note bend");
            assert!(pitch(&|s| s.note_bend(70, -3.0)).abs() <= 4.0, "{kind:?}: bend leaked to another note");
            let mut mt = [0.0; 12];
            mt[9] = 35.0;
            assert!((pitch(&|s| s.set_micro_tuning(mt)) - 35.0).abs() <= 6.0, "{kind:?} micro tuning");
            assert!((pitch(&|s| s.set_tuning_hz(452.0)) - 46.6).abs() <= 6.0, "{kind:?} A4");
        }
    }

    #[test]
    fn pedals_dampers_sympathetic_strings_and_pressure_behave() {
        let level_after = |prep: &dyn Fn(&mut PianoSynth), post: &dyn Fn(&mut PianoSynth), f: f64| {
            let mut s = PianoSynth::new(PianoKind::ConcertGrand, FS, 16, 5);
            s.set_control("reverb", 0.0);
            prep(&mut s);
            s.note_on(48, 100);
            render(&mut s, 0.5);
            s.note_off(48);
            post(&mut s);
            render(&mut s, 0.4);
            let (l, _) = render(&mut s, 0.5);
            20.0 * mag(&l, f).max(1e-12).log10()
        };
        let c3 = midi_to_hz(48.0 + railsback_cents(48, 1.0) / 100.0);
        let c4 = midi_to_hz(60.0 + railsback_cents(60, 1.0) / 100.0);
        let damped = level_after(&|_| {}, &|_| {}, c3);
        let pedal = level_after(&|s| s.control_change(64, 127), &|_| {}, c3);
        let half = level_after(&|s| s.control_change(64, 64), &|_| {}, c3);
        assert!(pedal > half + 6.0 && half > damped + 6.0, "sustain {pedal} half {half} damped {damped}");
        // Sostenuto catches only what is held when it goes down.
        let sost = level_after(&|_| {}, &|_| {}, c3);
        let mut s = PianoSynth::new(PianoKind::ConcertGrand, FS, 16, 5);
        s.set_control("reverb", 0.0);
        s.note_on(48, 100);
        render(&mut s, 0.3);
        s.control_change(66, 127);
        s.note_off(48);
        s.note_on(64, 90);
        render(&mut s, 0.2);
        s.note_off(64);
        render(&mut s, 0.6);
        let (l, _) = render(&mut s, 0.5);
        let held = 20.0 * mag(&l, c3).max(1e-12).log10();
        let e4 = 20.0 * mag(&l, midi_to_hz(64.0 + railsback_cents(64, 1.0) / 100.0)).max(1e-12).log10();
        assert!(held > sost + 20.0 && held > e4 + 12.0, "sostenuto: C3 {held} vs damped {sost}, E4 {e4}");
        // A silently held C4 is set ringing by C3 (its second partial), and stops when released.
        let silent = level_after(&|s| s.note_on(60, 1), &|_| {}, c4);
        let none = level_after(&|_| {}, &|_| {}, c4);
        let let_go = level_after(&|s| s.note_on(60, 1), &|s| s.note_off(60), c4);
        assert!(silent > none + 10.0 && silent > let_go + 10.0, "sympathetic {silent}, without {none}, released {let_go}");
        // Pressure = finger at mid-string: the fundamental dies, the octave stays.
        let open = level_after(&|s| s.control_change(64, 127), &|_| {}, c3);
        let pinched = level_after(&|s| s.control_change(64, 127), &|s| s.poly_pressure(48, 1.0), c3);
        assert!(open > pinched + 3.0, "pinch harmonic {open} -> {pinched}");
        // Una corda and voicing soften, release velocity changes the damper.
        let bright = |prep: &dyn Fn(&mut PianoSynth)| {
            let mut s = PianoSynth::new(PianoKind::ConcertGrand, FS, 8, 5);
            s.set_control("reverb", 0.0);
            prep(&mut s);
            s.note_on(60, 100);
            let (l, _) = render(&mut s, 0.3);
            let d: Vec<f32> = l[2400..].windows(3).map(|w| w[2] - 2.0 * w[1] + w[0]).collect();
            rms(&d) / rms(&l[2400..])
        };
        let (b0, b1, b2, b3) = (bright(&|_| {}), bright(&|s| s.control_change(67, 127)), bright(&|s| s.control_change(70, 0)), bright(&|s| s.note_timbre(60, 1.0)));
        assert!(b0 > 1.15 * b1 && b0 > 1.15 * b2 && b3 > 1.15 * b0, "una corda {b1}, soft voicing {b2}, hard timbre {b3} vs {b0}");
    }

    #[test]
    fn dream_ep_speaks_in_tune_and_is_click_free() {
        assert_eq!(PianoKind::from_name("dream_ep"), PianoKind::DreamEp);
        let mut s = PianoSynth::new(PianoKind::DreamEp, FS, 16, 7);
        s.set_control("reverb", 0.0);
        s.set_control("quadratic_effect", 0.0);
        for note in [36u8, 48, 60, 72, 84] {
            s.panic();
            s.note_on(note, 85);
            let (l, r) = render(&mut s, if note < 48 { 1.0 } else { 0.4 });
            let m: Vec<f32> = l.iter().zip(&r).map(|(a, b)| 0.5 * (a + b)).collect();
            assert!(rms(&m[2400..]) > 3e-5, "dream_ep note {note} silent");
            let b = inharmonicity_b(note, PianoKind::DreamEp);
            let k: f64 = if note < 48 { 3.0 } else { 1.0 };
            let f1 = midi_to_hz(note as f64 + railsback_cents(note, 1.0) / 100.0);
            let fk = k * f1 * ((1.0 + b * k * k) / (1.0 + b)).sqrt();
            let c = cents_near(&m[2400..], fk);
            assert!(c.abs() < 6.0, "dream_ep note {note}: {c} cents off");
            assert_eq!(clicks(&m), 0, "dream_ep note {note}: clicks");
        }
    }
}
