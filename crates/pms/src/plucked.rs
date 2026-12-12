//! Plucked strings (`PluckedSynth`): concert pedal harp, lever (Celtic) harp and two
//! voicings of one nylon-string classical guitar.
//!
//! Model
//!   - String: a modal bank. Partial k of a stiff string, `f_k = k f0 sqrt(1 + B k^2)`, is
//!     one complex resonator. Its loss is the string's own (`d0 + d1 f + d2 f^2`, by register:
//!     wound, gut, nylon) plus what the bridge takes, which follows the body admittance, so
//!     strongly radiated partials die first. The lowest partials have a second, weakly
//!     coupled polarization: slightly detuned, slower, quieter (two-stage decay, slow beats).
//!   - Pluck: the finger is a force at `beta L`. It loads the string along a ramp (the push,
//!     heard as a faint precursor), then lets go in two stages: the flesh rolls off
//!     (critically damped, cutoff = hardness) and the nail snaps the rest. Mode k takes
//!     `sin(k pi beta)` of that force, so the comb, the 1/k spectrum and the transient come
//!     from one time-domain signal. Re-plucking a ringing string adds a new force while the
//!     finger contact damps the old motion (tremolo). Loud plucks start sharp (tension).
//!   - Bridge and body: the summed bridge force drives body modes. Each mode has a shape
//!     along the bridge (`1 + b u`, u = string position) and its own gain to the left and
//!     right microphone: the stereo image is radiated by the mode shapes, not panned. Above
//!     them a dense plate field rings briefly after each release (the woody knock).
//!   - Sympathetic strings: every free string (all of them on a harp, the open ones on a
//!     guitar) is a lossy comb on the bridge, retuned by the pedals.
//!   - Hands: note-off damping (guitar; harp strings ring on), let-ring pedal, sostenuto,
//!     palm mute, harmonics (finger on a node), string choice by left-hand position, slurs
//!     (hammer-on, pull-off, slide) on one guitar string, vibrato, bends, buzz, squeaks.
//!   - Wear (`wear.rs`): slipped tuning and drifting pins, worn nails, dead and false
//!     strings, buzzing discs / frets, a tired, rattling soundboard. Zero wear is bit-exact.
//!
//! MIDI: CC1 vibrato, 7 volume, 64 let ring, 66 sostenuto, 67 soft, 70 voicing, 72 release,
//! 73 attack, 74 brightness, 75 decay, 91 room (Pianoteq's map for 64..75), the rest in
//! `CONTROLS` / `GUITAR_CONTROLS`. Pitch bend, channel and poly pressure (vibrato), per-note
//! bend and timbre, release velocity, A4 and per-class micro tuning are all live.
//!
//! The numeric tables between the FIT markers are fitted to the non-held-out reference
//! notes with a closed-form model of exactly this signal path.

#[path = "plucked_partials.rs"]
mod partials;

use crate::modal_bank::{Bank, Colour, Shape};
use crate::dsp::{DcBlocker, Rng, TWO_PI};
use crate::instrument::{ControlGroup, ControlSpec, PmsInstrument};
use crate::reverb::StageAmbience;
use crate::wear::{Wear, WearDomain};
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PluckedKind {
    ConcertHarp,
    CelticHarp,
    ClassicalGuitar,
    GuitarArpeggios,
}

impl PluckedKind {
    pub fn from_name(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "celtic" | "celtic_harp" | "lever" | "lever_harp" => Self::CelticHarp,
            "guitar" | "classical" | "classical_guitar" | "nylon" => Self::ClassicalGuitar,
            "arpeggio" | "arpeggios" | "guitar_arpeggios" | "fingerstyle" => Self::GuitarArpeggios,
            _ => Self::ConcertHarp,
        }
    }
    pub fn is_harp(self) -> bool {
        matches!(self, Self::ConcertHarp | Self::CelticHarp)
    }
    pub fn is_guitar(self) -> bool {
        !self.is_harp()
    }
    fn spec(self) -> &'static Spec {
        match self {
            Self::ConcertHarp => &CONCERT,
            Self::CelticHarp => &CELTIC,
            Self::ClassicalGuitar => &CLASSICAL,
            Self::GuitarArpeggios => &ARPEGGIO,
        }
    }
}

/// Legacy parameter block (v1 API). Still honoured: each field scales the calibrated model.
#[derive(Clone, Copy, Debug)]
pub struct PluckedParams {
    pub kind: PluckedKind,
    /// Pluck point as a fraction of the string; 0 keeps the calibrated register curve.
    pub pluck_position: f64,
    /// 0 nail .. 1 flesh; 0.5 is the calibrated finger.
    pub finger_softness: f64,
    /// Body mode level, 1 = calibrated.
    pub body_resonance: f64,
    /// Sympathetic string level, 1 = calibrated.
    pub sympathetic: f64,
    /// Finger noise level, 1 = calibrated.
    pub mechanical_noise: f64,
    pub tuning_hz: f64,
    pub reverb_amount: f64,
    pub room_size: f64,
    pub reverb_damping: f64,
    pub mic_spread: f64,
    pub volume: f64,
}

impl PluckedParams {
    pub fn for_kind(kind: PluckedKind) -> Self {
        Self {
            kind,
            pluck_position: 0.0,
            finger_softness: 0.5,
            body_resonance: 1.0,
            sympathetic: 1.0,
            mechanical_noise: 1.0,
            tuning_hz: 440.0,
            reverb_amount: 0.0,
            room_size: if kind.is_harp() { 0.9 } else { 0.65 },
            reverb_damping: 0.5,
            mic_spread: 0.7,
            volume: 1.0,
        }
    }
}

// ---------------------------------------------------------------------------
// Instrument tables
// ---------------------------------------------------------------------------

/// Fitted to the non-held-out reference notes. Register curves are anchors over MIDI pitch,
/// interpolated linearly: where the string material or the hand position changes.
struct Fit {
    an: &'static [f64],
    /// Pluck point (fraction of the sounding length).
    beta: &'static [f64],
    /// Flesh release cutoff, Hz, at velocity 1.
    fc: &'static [f64],
    /// Nail share of the release, dB, at velocity 0.7.
    r: &'static [f64],
    /// Pluck force, dB, at velocity 0.7.
    l0: &'static [f64],
    /// Loss law, dB/s: d0 + d1 f_kHz + d2 f_kHz^2.
    d0: &'static [f64],
    /// Extra bridge loss of the fundamental, dB/s: the board under each string is most mobile
    /// near that string's own pitch.
    df: &'static [f64],
    d1: &'static [f64],
    d2: f64,
    /// Loss into the bridge, dB/s per unit of body admittance at C4, and its growth per octave
    /// (shorter strings: more reflections per second at the same tension).
    c0: f64,
    ck: f64,
    /// Second polarization: level into the bridge and loss relative to the string's own.
    pa: &'static [f64],
    pl: f64,
    /// Velocity laws: force exponent, cutoff exponent, nail dB per unit velocity.
    gam: f64,
    kap: f64,
    rv: f64,
    /// Body modes: Hz, Q, gain to left mic, gain to right mic, shape slope along the bridge.
    modes: &'static [[f64; 5]],
    /// Stiffness-controlled residual (flat) path to each mic, and right-minus-left delay, s.
    dl: f64,
    dr: f64,
    tau: f64,
    inh: &'static [(f64, f64)],
    /// Tuning stretch of the reference instrument, cents.
    stretch: &'static [(f64, f64)],
    /// How a softer or harder stroke than velocity 90 tilts the overtones, dB per octave above the fundamental.
    tilt: &'static [(f64, f64)],
}

struct Spec {
    fit: &'static Fit,
    lo: u8,
    hi: u8,
    /// Output makeup, dB.
    gain_db: f64,
    /// Finger push time, ms (lengthened for strings whose period is longer).
    push_ms: f64,
    /// Second polarization detune.
    pol_det: f64,
    /// Sympathetic coupling (bridge force into each free string).
    symp: f64,
    /// Default `release` control: 1 = strings ring on after note-off (harps).
    release: f64,
    /// Tension modulation: cents sharp at full velocity for C2, scaled by 1/f0.
    tm_cents: f64,
    /// Dense upper plate modes: level and decay time (s).
    diffuse: f64,
    diffuse_t60: f64,
    /// CC67 at 127: level (dB), flesh cutoff factor, nail share (dB).
    soft_db: f64,
    soft_fc: f64,
    soft_r: f64,
}

// BEGIN FIT TABLES (generated from the reference fit; do not hand-edit)
static FIT_CONCERT_HARP: Fit = Fit {
    an: &[24.0, 36.0, 48.0, 60.0, 72.0, 91.0], beta: &[0.47622, 0.48894, 0.31395, 0.35786, 0.47, 0.47404], fc: &[2112.4, 403.2, 2235.5, 937.83, 436.77, 494.96], r: &[-29.354, -9.5426, -12.689, -5.4923, -21.594, -17.113], l0: &[-12.925, -6.9473, -14.975, -21.365, 3.6799, -0.058479],
    d0: &[7.7225, 5.9275, 3.3908, 7.8485, 1.7218, 34.524], df: &[30.828, 7.9705, 14.478, 10.787, 14.456, 8.5181e-09], d1: &[1.8352, 1.4891, 17.149, 2.1331, 17.433, 2.0059e-06], d2: 4.5512, c0: 66.332, ck: 0.5816, pa: &[0.066488, 0.068525, 0.095148, 0.11263, 0.0439, 0.034667], pl: 0.26689, gam: 1.4908, kap: 0.17758, rv: 19.364,
    modes: &[[61.12, 8.023, -0.0873, -0.0873, -0.2078], [80.47, 7.913, -0.5598, -0.4501, 0.9670], [123.94, 9.657, 0.0465, -0.1286, -0.5252], [153.28, 8.323, 0.1891, 0.1891, -0.2560], [225.29, 17.732, -0.4378, -0.4294, -0.5694], [342.85, 11.620, 0.6921, 0.7258, 0.1500], [461.72, 27.674, 0.1556, -0.1569, -0.9567], [604.56, 29.786, 0.7741, 0.3071, 0.7743], [842.03, 11.219, -0.1882, 0.2209, 0.0975], [1162.05, 15.832, -0.6177, 0.0770, 0.1651], [1579.67, 35.058, -0.2725, -0.2462, -0.3013], [2380.44, 10.096, 0.3522, -0.5468, -0.0207], [2889.69, 30.609, -0.5352, -0.3447, 0.1389], [3979.08, 10.920, 0.1329, 0.1210, -0.0624], [5950.10, 15.443, -0.3968, -0.7936, -0.5866], [8178.46, 20.940, -0.4284, -0.4647, 0.1421]],
    dl: 0.069116, dr: 0.06095, tau: -5.634e-05,
    inh: &[(24.0, 0.00026), (36.0, 5e-05), (48.0, 0.00016), (60.0, 0.00026), (72.0, 0.00019), (91.0, 0.0008)],
    stretch: &[(24.0, -8.7), (36.0, -2.5), (48.0, -0.8), (60.0, -2.3), (72.0, 1.7), (91.0, 8.0)],
    tilt: &[(38.0, 0.3), (60.0, -0.4), (90.0, 0.0), (125.0, 0.7)],
};
static FIT_CELTIC_HARP: Fit = Fit {
    an: &[36.0, 48.0, 60.0, 84.0], beta: &[0.22404, 0.35627, 0.15566, 0.20857], fc: &[5553.9, 1468.4, 303.21, 3364.5], r: &[-12.161, -19.606, -23.264, -9.8946], l0: &[-4.2663, -6.0655, 2.6313, -7.9826],
    d0: &[0.52618, 1.2039, 3.9026, 20.853], df: &[44.854, 0.001305, 0.0064167, 25.886], d1: &[29.35, 31.308, 24.584, 10.824], d2: 2.5935e-06, c0: 5.2821, ck: -0.99951, pa: &[0.49984, 0.12157, 0.24298, 0.039942], pl: 0.43332, gam: 1.2416, kap: 0.59112, rv: 30.196,
    modes: &[[79.44, 7.012, -0.2267, -0.2412, 0.8526], [159.86, 9.996, -0.0841, -0.0679, -0.9603], [224.50, 20.767, -0.1531, -0.2424, -0.7927], [270.96, 34.628, 0.1280, 0.1280, -0.2971], [370.08, 7.063, 0.3276, 0.4974, -0.6015], [573.13, 12.377, 0.6441, 0.4124, -0.9986], [793.94, 39.872, 0.2782, -0.3359, -1.0000], [1119.06, 33.429, -0.1148, -0.1168, 0.4699], [1535.38, 16.459, -1.0929, -1.1847, 0.7418], [1836.49, 39.291, -0.6047, 1.2844, 0.4885], [2402.16, 11.005, -0.2046, 0.2042, 0.9815], [4842.31, 9.517, 0.5069, -0.5073, -1.0000], [5373.28, 26.352, -0.4304, -0.5945, -0.2529], [7702.73, 17.778, 0.1204, -0.6370, -0.9726]],
    dl: -0.0043149, dr: 0.02007, tau: -6.386e-05,
    inh: &[(36.0, 0.00013), (48.0, 0.00037), (60.0, 0.0003), (84.0, 0.00063)],
    stretch: &[(36.0, -4.1), (48.0, -1.9), (60.0, -1.7), (84.0, 4.3)],
    tilt: &[(38.0, 1.4), (90.0, 0.0), (125.0, 0.9)],
};
static FIT_CLASSICAL_GUITAR: Fit = Fit {
    an: &[40.0, 45.0, 55.0, 59.0, 76.0], beta: &[0.20381, 0.19594, 0.19432, 0.17959, 0.2288], fc: &[1196.7, 6153.4, 579.24, 60.0, 1033.5], r: &[-1.8289, -49.732, -7.2701, -0.44317, -13.615], l0: &[-13.161, -16.156, -9.5402, -18.31, -7.1761],
    d0: &[9.4728, 7.0499, 11.543, 6.2174, 21.805], df: &[0.165, 0.20399, 7.3543, 7.2859, 7.3266], d1: &[2.6405e-07, 0.24158, 4.1058, 3.3848, 1.6716], d2: 3.2995, c0: 0.57355, ck: 2.4998, pa: &[0.0051431, 0.10267, 0.049832, 0.021323, 0.016034], pl: 0.1306, gam: 1.1, kap: 0.58745, rv: 15.452,
    modes: &[[85.41, 7.854, -0.5417, -0.5416, 0.5169], [108.24, 8.915, 0.1187, 0.0920, -0.1376], [155.13, 7.000, 0.1286, 0.1358, 0.0343], [191.04, 7.005, -0.0675, 0.0815, -0.3692], [257.60, 22.172, 0.3504, 0.7616, 0.1759], [305.39, 12.898, 0.8570, 0.8570, -0.1505], [416.09, 30.129, 0.7792, -0.8264, -0.9075], [552.06, 39.999, 0.3599, 0.5949, -0.6287], [756.53, 7.008, -0.1270, -0.1290, -0.2112], [1012.76, 15.524, -0.0561, 0.0811, 0.8127], [1267.71, 29.254, -0.5516, -0.6936, 0.3180], [1783.19, 8.298, -0.1267, -0.4153, -0.2743], [2345.48, 7.912, -0.3844, -0.2114, -0.3973], [3140.19, 11.704, -0.1243, -0.1777, -0.4411], [4138.76, 7.024, -0.1825, -0.4587, 0.0692], [5951.13, 19.263, 0.1195, -0.7761, -0.8417]],
    dl: 0.28852, dr: 0.25984, tau: -0.0002559,
    inh: &[(40.0, 4e-05), (45.0, 8e-06), (55.0, 4e-06), (59.0, 0.00014), (64.0, 0.0001), (76.0, 0.00079)],
    stretch: &[(40.0, -3.7), (45.0, -1.7), (55.0, 0.1), (59.0, -1.4), (76.0, 0.3)],
    tilt: &[(36.0, -0.9), (65.0, -0.9), (90.0, 0.0), (125.0, 0.5)],
};
static FIT_GUITAR_ARPEGGIOS: Fit = Fit {
    an: &[40.0, 45.0, 55.0, 59.0, 76.0], beta: &[0.19679, 0.19594, 0.1903, 0.17059, 0.22626], fc: &[1093.2, 4883.5, 345.31, 60.0, 753.7], r: &[-5.433, -50.0, -11.618, -0.44677, -14.515], l0: &[-9.9228, -13.508, -6.7607, -16.07, -4.8202],
    d0: &[9.4, 7.0499, 10.261, 7.8352, 22.547], df: &[3.1397e-07, 0.20399, 3.0923, 2.0443, 4.6199], d1: &[2.2469, 0.24158, 8.0645, 6.0597, 2.7774], d2: 1.8473, c0: 0.046518, ck: 2.4999, pa: &[0.064375, 0.10267, 0.053204, 0.038116, 0.023789], pl: 0.10206, gam: 1.1, kap: 0.38785, rv: 13.531,
    modes: &[[83.51, 7.963, -0.5190, -0.4569, 0.5647], [108.55, 9.127, 0.0987, 0.1064, -0.1283], [158.90, 7.036, -0.0876, 0.0877, 0.0070], [198.99, 7.437, 0.1221, 0.1221, -0.3052], [271.95, 22.290, 0.5359, 0.5553, 0.3019], [316.77, 13.978, 0.8967, 0.8144, -0.0186], [413.40, 34.121, 0.7790, -0.7440, -0.8508], [520.12, 31.405, 0.3352, 0.8113, -0.7743], [726.22, 8.286, -0.0782, -0.0852, -0.5734], [975.38, 15.870, -0.0848, 0.0439, 0.6429], [1248.42, 28.296, -0.6544, -0.6553, 0.1241], [1732.97, 7.013, -0.1679, -0.3423, -0.3759], [2404.57, 7.073, -0.2890, -0.2117, -0.2118], [3143.49, 9.396, -0.2557, -0.1657, -0.2225], [4254.75, 7.000, -0.2688, -0.3042, 0.0440], [5991.04, 19.680, 0.0435, -0.7139, -0.7667]],
    dl: 0.26595, dr: 0.2303, tau: -0.0002631,
    inh: &[(40.0, 4e-05), (45.0, 8e-06), (55.0, 4e-06), (59.0, 0.00014), (64.0, 0.0001), (76.0, 0.00079)],
    stretch: &[(40.0, -2.5), (55.0, 1.2), (64.0, -0.4)],
    tilt: &[(38.0, -0.7), (90.0, 0.0), (125.0, 0.5)],
};
// END FIT TABLES

static CONCERT: Spec = Spec { fit: &FIT_CONCERT_HARP, lo: 23, hi: 103, gain_db: 9.0, push_ms: 5.0, pol_det: 4e-4, symp: 2.5, release: 1.0, tm_cents: 9.0, diffuse: 1.5, diffuse_t60: 0.3, soft_db: -3.9, soft_fc: 0.7, soft_r: -6.0 };
static CELTIC: Spec = Spec { fit: &FIT_CELTIC_HARP, lo: 36, hi: 93, gain_db: 4.0, push_ms: 5.0, pol_det: 4e-4, symp: 0.8, release: 1.0, tm_cents: 6.0, diffuse: 1.5, diffuse_t60: 0.3, soft_db: -2.4, soft_fc: 0.7, soft_r: -6.0 };
static CLASSICAL: Spec = Spec { fit: &FIT_CLASSICAL_GUITAR, lo: 40, hi: 83, gain_db: 6.0, push_ms: 11.0, pol_det: 5e-4, symp: 1.2, release: 0.36, tm_cents: 5.0, diffuse: 1.5, diffuse_t60: 0.3, soft_db: -0.3, soft_fc: 0.93, soft_r: -1.5 };
static ARPEGGIO: Spec = Spec { fit: &FIT_GUITAR_ARPEGGIOS, lo: 40, hi: 83, gain_db: 6.0, push_ms: 11.0, pol_det: 5e-4, symp: 1.2, release: 0.36, tm_cents: 5.0, diffuse: 1.5, diffuse_t60: 0.3, soft_db: -0.3, soft_fc: 0.93, soft_r: -1.5 };

/// The string a reference note was played on (the highest open string that reaches it).
fn guitar_string(hm: f64) -> usize {
    GUITAR_OPEN.iter().rposition(|&o| o as f64 <= hm).unwrap_or(0)
}
fn guitar_open(hm: f64) -> f64 {
    (GUITAR_OPEN[guitar_string(hm)] as f64).min(hm)
}

const GUITAR_OPEN: [u8; 6] = [40, 45, 50, 55, 59, 64];

fn lerp(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let n = xs.len().min(ys.len());
    if x <= xs[0] {
        return ys[0];
    }
    for i in 1..n {
        if x <= xs[i] {
            return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
        }
    }
    ys[n - 1]
}

fn lerp_pairs(t: &[(f64, f64)], x: f64, log: bool) -> f64 {
    let f = |v: f64| if log { v.ln() } else { v };
    let mut y = f(t[t.len() - 1].1);
    if x <= t[0].0 {
        y = f(t[0].1);
    } else {
        for i in 1..t.len() {
            if x <= t[i].0 {
                y = f(t[i - 1].1) + (f(t[i].1) - f(t[i - 1].1)) * (x - t[i - 1].0) / (t[i].0 - t[i - 1].0);
                break;
            }
        }
    }
    if log { y.exp() } else { y }
}

#[inline]
fn db(x: f64) -> f64 {
    10f64.powf(x / 20.0)
}

// ---------------------------------------------------------------------------
// Controls
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
enum C {
    PluckPos,
    Hardness,
    Nail,
    Angle,
    Attack,
    Soft,
    Bright,
    Decay,
    Release,
    Sustain,
    BodyRes,
    BodySize,
    BodyDamp,
    Symp,
    Age,
    Noise,
    Vibrato,
    Harmonic,
    Mute,
    Spread,
    Room,
    Volume,
    Buzz,
    Stroke,
    Position,
    Legato,
    Squeak,
    PedalKey,
    Voicing,
    Thump,
}
const NC: usize = 30;

use ControlGroup::{Excitation, Mechanics, Performance, Resonator, Space};
const fn cs(id: &'static str, name: &'static str, g: ControlGroup, cc: u8) -> ControlSpec {
    ControlSpec::new(id, name, g, Some(cc))
}
const fn bi(id: &'static str, name: &'static str, g: ControlGroup, cc: u8) -> ControlSpec {
    ControlSpec::bipolar(id, name, g, Some(cc))
}

/// Shared head of both tables: (which, spec). CCs 64/67/70/72/73/74/75 follow Pianoteq.
const COMMON: [(C, ControlSpec); 24] = [
    (C::PluckPos, bi("pluck_position", "Pluck position (bridge .. middle)", Excitation, 16)),
    (C::Hardness, bi("finger_hardness", "Finger hardness (flesh .. hard)", Excitation, 71)),
    (C::Nail, bi("nail", "Nail share of the release", Excitation, 17)),
    (C::Angle, bi("pluck_angle", "Pluck angle (into the top .. along it)", Excitation, 18)),
    (C::Attack, bi("attack", "Finger push time", Excitation, 73)),
    (C::Soft, cs("soft", "Soft / sons etouffes", Performance, 67)),
    (C::Bright, bi("brightness", "String brightness (high-frequency loss)", Resonator, 74)),
    (C::Decay, bi("decay", "String decay time", Resonator, 75)),
    (C::Release, cs("release", "Release damping time (1 = ring on)", Performance, 72)),
    (C::BodyRes, bi("body_resonance", "Body mode level", Resonator, 19)),
    (C::BodySize, bi("body_size", "Body size", Resonator, 20)),
    (C::BodyDamp, bi("body_damping", "Body wood damping", Resonator, 21)),
    (C::Symp, bi("sympathetic", "Sympathetic strings", Resonator, 22)),
    (C::Age, cs("string_age", "String age (new .. dead)", Mechanics, 23)),
    (C::Noise, cs("finger_noise", "Finger noise", Mechanics, 24)),
    (C::Vibrato, cs("vibrato", "Vibrato depth", Performance, 1)),
    (C::Harmonic, cs("harmonic", "Harmonics (off, octave, 12th, 2 octaves, +3rd)", Performance, 25)),
    (C::Mute, cs("mute", "Palm / hand mute", Performance, 26)),
    (C::Spread, bi("mic_spread", "Microphone spacing", Space, 27)),
    (C::Room, cs("room", "Room", Space, 91)),
    (C::Volume, cs("volume", "Volume", Space, 7)),
    (C::Buzz, cs("buzz", "Buzz (pedal disc, lever or fret)", Mechanics, 28)),
    (C::Voicing, bi("voicing", "Voicing: how long the upper partials sing", Resonator, 70)),
    (C::Thump, cs("thump", "Body thump: the top springing back at the release", Excitation, 76)),
];

const fn build<const N: usize, const X: usize>(extra: [(C, ControlSpec); X]) -> ([C; N], [ControlSpec; N]) {
    let mut w = [C::PluckPos; N];
    let mut s = [COMMON[0].1; N];
    let mut i = 0;
    while i < N {
        let e = if i < 24 { COMMON[i] } else { extra[i - 24] };
        w[i] = e.0;
        s[i] = e.1;
        i += 1;
    }
    (w, s)
}

const HARP_T: ([C; 25], [ControlSpec; 25]) = build([(C::PedalKey, bi("pedal_key", "Pedals / levers: key (7 flats .. 7 sharps)", Mechanics, 29))]);
const GUITAR_T: ([C; 29], [ControlSpec; 29]) = build([
    (C::Sustain, cs("sustain", "Let ring", Performance, 64)),
    (C::Stroke, cs("stroke", "Free stroke .. rest stroke", Excitation, 30)),
    (C::Position, cs("position", "Left-hand position (nut .. 12th fret)", Performance, 31)),
    (C::Legato, cs("legato", "Slurs on one string (off, hammer-on, slide)", Performance, 68)),
    (C::Squeak, cs("squeak", "String squeak and finger release noise", Mechanics, 85)),
]);
/// Control table of the harps. The guitars have their own (`GUITAR_CONTROLS`).
pub static CONTROLS: &[ControlSpec] = &HARP_T.1;
pub static GUITAR_CONTROLS: &[ControlSpec] = &GUITAR_T.1;
static HARP_WHICH: &[C] = &HARP_T.0;
static GUITAR_WHICH: &[C] = &GUITAR_T.0;

fn defaults(kind: PluckedKind) -> [f64; NC] {
    let mut d = [0.5; NC];
    for c in [C::Thump, C::Soft, C::Sustain, C::Age, C::Vibrato, C::Harmonic, C::Mute, C::Room, C::Buzz, C::Stroke, C::Position, C::Legato] {
        d[c as usize] = 0.0;
    }
    d[C::Noise as usize] = 0.2;
    d[C::Squeak as usize] = 0.2;
    d[C::Volume as usize] = 0.8;
    d[C::Release as usize] = kind.spec().release;
    d
}

// ---------------------------------------------------------------------------
// One string
// ---------------------------------------------------------------------------

const KMAX: usize = 96;
const NPOL: usize = 20;
const NRES: usize = KMAX + NPOL;
const TICK: usize = 32;
const FMAX: f64 = 12_500.0;

#[derive(Clone, Copy, PartialEq)]
enum Ph {
    Idle,
    Push,
    Rel,
}

/// Everything one pluck needs, resolved from tables, controls and wear at note-on.
/// Measured partials of one reference note: level dB against the smooth string law and loss in dB/s, then the second polarization: level, loss ratio and detune (1e-4) re the first; last, the phase
/// in which the partial leaves the finger and the second polarization's phase against it (radians).
type NoteTable = (f64, &'static [[f32; 10]]);

/// Partial k at pitch `hm`: level and loss glide between the measured notes; the texture of the
/// polarization pairs comes from the nearer one.
fn measured(t: &[NoteTable], k: usize, hm: f64) -> Option<[f64; 10]> {
    let hi = t.iter().position(|n| n.0 >= hm).unwrap_or(t.len().checked_sub(1)?);
    let lo = if t[hi].0 >= hm { hi.saturating_sub(1) } else { hi };
    let x = if hi > lo { ((hm - t[lo].0) / (t[hi].0 - t[lo].0)).clamp(0.0, 1.0) } else { 0.0 };
    let at = |n: &NoteTable| -> [f64; 10] {
        // above the last measured partial its trend fades out
        match n.1.get(k - 1) {
            Some(r) => r.map(|v| v as f64),
            None => n.1.last().map_or([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], |r| [r[0] as f64, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, r[7] as f64, 0.0, 0.0]),
        }
    };
    let (a, b) = (at(&t[lo]), at(&t[hi]));
    let near = if x < 0.5 { a } else { b };
    Some([a[0] + (b[0] - a[0]) * x, if a[1] > 0.0 && b[1] > 0.0 { (a[1].ln() * (1.0 - x) + b[1].ln() * x).exp() } else { a[1].max(b[1]) }, near[2], near[3], near[4], near[5], near[6], a[7] + (b[7] - a[7]) * x, near[8], near[9]])
}

#[derive(Clone, Copy)]
struct Pluck {
    tab: &'static [NoteTable],
    hm: f64,
    /// The loss law with every control at its default: d0, d1, d2, bridge, fundamental.
    law: [f64; 5],
    f0: f64,
    cents: f64,
    inh: f64,
    beta: f64,
    fc: f64,
    r: f64,
    force: f64,
    push: usize,
    d0: f64,
    d1: f64,
    d2: f64,
    pol_in: f64,
    pol_out: f64,
    pol_loss: f64,
    pol_det: f64,
    couple: f64,
    df: f64,
    voi: f64,
    voi_add: f64,
    fit: &'static Fit,
    u: f64,
    noise: f64,
    tm: f64,
    contact: f64,
    slip: f64,
    rel_sig: f64,
    buzz: f64,
    /// False string (wear): partial frequencies wander off the stiff-string law.
    falsity: f64,
    tilt: f64,
    /// The ordinary pluck (velocity 90, every control at its default): point, flesh cutoff, nail share, force.
    plain_beta: f64,
    plain_fc: f64,
    plain_r: f64,
    plain_force: f64,
    glide: f64,
    thump: f64,
    seed: u32,
}

impl Pluck {
    /// How much of a partial at f the ordinary pluck excites: flesh lets go slowly, the nail at once.
    fn plain(&self, f: f64) -> f64 {
        let h = |fc: f64| {
            let x = f / fc;
            let m = 1.0 + x * x;
            ((1.0 - x * x) / (m * m), -2.0 * x / (m * m))
        };
        let (a, b) = (h(self.plain_fc), h(15_000.0));
        let (re, im) = ((1.0 - self.plain_r) * a.0 + self.plain_r * b.0, (1.0 - self.plain_r) * a.1 + self.plain_r * b.1);
        (re * re + im * im).sqrt().max(1e-3) * self.plain_force
    }
}

struct Voice {
    fs: f64,
    on: bool,
    note: u8,
    string: usize,
    fret: f64,
    held: bool,
    sost: bool,
    age: u64,
    n: usize,
    nk: usize,
    re: [f64; NRES],
    im: [f64; NRES],
    cr: [f64; NRES],
    ci: [f64; NRES],
    gin: [f64; NRES],
    /// Cosine and sine of each partial's starting phase.
    pc: [f64; NRES],
    ps: [f64; NRES],
    wout: [f64; NRES],
    /// What each partial sends to one side more than to the other: in step with it, and a quarter turn ahead.
    sa: [f64; NRES],
    sb: [f64; NRES],
    side: f64,
    c0: [f64; NRES],
    s0: [f64; NRES],
    rad: [f64; NRES],
    ratio: [f64; NRES],
    dfw: [f64; NRES],
    ph: Ph,
    t: usize,
    push_len: usize,
    f: f64,
    df: f64,
    rel_r: f64,
    fs0: f64,
    fn0: f64,
    tn: f64,
    en: f64,
    tt: f64,
    e: f64,
    q: f64,
    dq: f64,
    nz_amp: f64,
    nz_env: f64,
    f0: f64,
    cents_applied: f64,
    glide: f64,
    glide_k: f64,
    tm: f64,
    nbend: f64,
    npress: f64,
    timbre: f64,
    dsig: f64,
    dsig_applied: f64,
    contact: f64,
    rel_sig: f64,
    u: f64,
    env: f64,
    since: usize,
    buzz: f64,
    buzz_thr: f64,
    buzz_prev: f64,
    /// Force the finger let go of during this sample: the pluck's own impulse.
    imp: f64,
    f_prev: f64,
    /// Contact of the fingertip, 0 = string held still, 1 = free: it closes as the finger lands and
    /// opens over `slip` samples while the string rolls off the flesh.
    free: f64,
    free0: f64,
    since_rel: f64,
    slip: f64,
}

struct TickCtx {
    sustain: bool,
    mute_sig: f64,
    cents: f64,
    vib: f64,
    vib_depth: f64,
    drift: f64,
}

impl Voice {
    fn new(fs: f64) -> Self {
        Self {
            fs,
            on: false,
            note: 0,
            string: 0,
            fret: 0.0,
            held: false,
            sost: false,
            age: 0,
            n: 0,
            nk: 0,
            re: [0.0; NRES],
            im: [0.0; NRES],
            cr: [0.0; NRES],
            ci: [0.0; NRES],
            gin: [0.0; NRES],
            pc: [1.0; NRES],
            ps: [0.0; NRES],
            wout: [0.0; NRES],
            sa: [0.0; NRES],
            sb: [0.0; NRES],
            side: 0.0,
            c0: [0.0; NRES],
            s0: [0.0; NRES],
            rad: [0.0; NRES],
            ratio: [0.0; NRES],
            dfw: [0.0; NRES],
            ph: Ph::Idle,
            t: 0,
            push_len: 1,
            f: 0.0,
            df: 0.0,
            rel_r: 0.0,
            fs0: 0.0,
            fn0: 0.0,
            tn: 0.0,
            en: 0.0,
            tt: 0.0,
            e: 0.0,
            q: 0.0,
            dq: 0.0,
            nz_amp: 0.0,
            nz_env: 0.0,
            f0: 440.0,
            cents_applied: 0.0,
            glide: 0.0,
            glide_k: 0.0,
            tm: 0.0,
            nbend: 0.0,
            npress: 0.0,
            timbre: 0.5,
            dsig: 0.0,
            dsig_applied: 0.0,
            contact: 0.0,
            rel_sig: 0.0,
            u: 0.0,
            env: 0.0,
            since: 0,
            buzz: 0.0,
            buzz_thr: 1.0,
            buzz_prev: 0.0,
            imp: 0.0,
            f_prev: 0.0,
            free: 1.0,
            free0: 0.0,
            since_rel: 0.0,
            slip: 480.0,
        }
    }

    fn kill(&mut self) {
        self.on = false;
        self.held = false;
        self.sost = false;
        self.ph = Ph::Idle;
        self.f = 0.0;
        self.env = 0.0;
        self.re = [0.0; NRES];
        self.im = [0.0; NRES];
        self.buzz_prev = 0.0;
        self.imp = 0.0;
        self.f_prev = 0.0;
    }

    /// (Re)build the partial tables for a pitch. Vibration already on the string is kept.
    fn string_setup(&mut self, p: &Pluck) {
        let mut k_top = 0;
        for k in 1..=KMAX {
            let kf = k as f64;
            if kf * p.f0 * (1.0 + p.inh * kf * kf).sqrt() > FMAX {
                break;
            }
            k_top = k;
        }
        let k_top = k_top.max(1);
        let mut h = p.seed.wrapping_mul(2_654_435_761).max(1);
        for e in 0..NRES {
            let (k, pol) = if e < NPOL { (e + 1, true) } else { (e - NPOL + 1, false) };
            let live = k <= k_top;
            if e >= NPOL + self.nk.min(k_top) || (pol && !live) {
                self.re[e] = 0.0;
                self.im[e] = 0.0;
            }
            if !live {
                self.ratio[e] = 0.0;
                self.rad[e] = 0.0;
                self.wout[e] = 0.0;
                self.dfw[e] = 0.0;
                continue;
            }
            let kf = k as f64;
            let mut ratio = kf * (1.0 + p.inh * kf * kf).sqrt();
            if p.falsity > 0.0 {
                h ^= h << 13;
                h ^= h >> 17;
                h ^= h << 5;
                ratio *= 1.0 + p.falsity * 0.004 * ((h >> 8) as f64 / 8_388_608.0 - 1.0) * (kf - 1.0).min(4.0);
            }
            let fk = ratio * p.f0 / 1000.0;
            let mut loss = p.d0 + p.d1 * fk + p.d2 * fk * fk;
            let mut plain = p.law[0] + p.law[1] * fk + p.law[2] * fk * fk;
            let m = measured(p.tab, k, p.hm);
            (self.ps[e], self.pc[e]) = (0.0, 1.0);
            if pol && m.is_none() {
                ratio *= 1.0 + p.pol_det;
                loss *= p.pol_loss;
            } else {
                // The in-plane polarization also loses energy through the bridge, most where
                // the body admittance peaks: strongly radiated partials die first.
                let f = fk * 1000.0;
                let mut y = 0.0;
                for md in p.fit.modes {
                    let (fm, q, sh) = (md[0], md[1], 1.0 + md[4] * p.u);
                    let g = f * fm / q;
                    y += 0.5 * (md[2] * md[2] + md[3] * md[3]) * sh * sh * g * g / ((fm * fm - f * f).powi(2) + g * g);
                }
                loss += p.couple * y * if k == 1 { 1.0 } else { p.voi } + p.voi_add * (1.0 - 1.0 / kf);
                plain += p.law[3] * y;
                if k == 1 {
                    loss += p.df;
                    plain += p.law[4];
                }
            }
            let mut level = if pol { p.pol_out } else { 1.0 };
            (self.sa[e], self.sb[e]) = (0.0, 0.0);
            if let Some([g, l, pg, pl, pd, ph, pp, dc, sa, sb]) = m {
                (self.sa[e], self.sb[e]) = (sa, sb);
                // where the partial of this string was found, in cents above the pure harmonic
                ratio *= 2f64.powf(dc / 1200.0) / (1.0 + p.inh * kf * kf).sqrt();
                (self.ps[e], self.pc[e]) = if pol { ph + pp } else { ph }.sin_cos();
                // controls and wear act as the same factor on the measured loss as on the law
                if l > 0.0 {
                    loss *= l / plain.max(0.1);
                }
                // the table holds what reaches the bridge; what the ordinary pluck does (its point, its
                // flesh and nail) is taken out here and put back by the actual one, so hand, strength
                // and controls still act as physics, and strings between two measured ones stay sane
                level = db(g) / ((kf * PI * p.plain_beta).sin().abs().max(0.08) * p.plain(fk * 1000.0));
                if pol {
                    // the two planes meet the bridge differently: own decay, own pitch, and the
                    // beating between them is the shimmer of a real string
                    // (a wide split of the fundamental itself would read as a wrong pitch between measured notes)
                    ratio *= 1.0 + if k == 1 { pd.clamp(-60.0, 60.0) } else { pd } * 1e-4;
                    loss *= pl;
                    level *= pg;
                }
            }
            self.ratio[e] = ratio;
            self.rad[e] = (-loss / (8.685_889_6 * self.fs)).exp();
            self.dfw[e] = 1.0 + fk * 0.5;
            // 1/k: bridge force of mode k per unit pluck force.
            self.wout[e] = level / kf;
        }
        self.nk = k_top;
        self.n = (NPOL + k_top + 3) & !3;
        self.f0 = p.f0;
        self.retune(p.cents);
    }

    fn retune(&mut self, cents: f64) {
        let w0 = TWO_PI * self.f0 * 2f64.powf(cents / 1200.0) / self.fs;
        for e in 0..self.n {
            let w = w0 * self.ratio[e];
            let (s, c) = if w < 3.0 && w > 0.0 { w.sin_cos() } else { (0.0, 0.0) };
            self.c0[e] = c;
            self.s0[e] = s;
        }
        self.cents_applied = cents;
        self.rebuild();
    }

    fn rebuild(&mut self) {
        let d = self.dsig / self.fs;
        for e in 0..self.n {
            let g = self.rad[e] * (1.0 - (d * self.dfw[e]).min(0.6));
            self.cr[e] = self.c0[e] * g;
            self.ci[e] = self.s0[e] * g;
        }
        self.dsig_applied = self.dsig;
    }

    fn pluck(&mut self, p: &Pluck, note: u8, new_pitch: bool, age: u64) {
        let fresh = !self.on;
        if fresh {
            self.re = [0.0; NRES];
            self.im = [0.0; NRES];
            self.nk = 0;
            self.f = 0.0;
            self.env = 0.0;
            self.dsig = 0.0;
            self.glide = 0.0;
            self.tm = 0.0;
            self.nbend = 0.0;
            self.npress = 0.0;
            self.timbre = 0.5;
            self.buzz_prev = 0.0;
        }
        if new_pitch || !self.on {
            self.string_setup(p);
        } else {
            // Same string, same pitch: wake the partials that had died away.
            let k_top = self.nk.max(1);
            let mut full = 0;
            for e in NPOL..NRES {
                if self.ratio[e] > 0.0 {
                    full = e - NPOL + 1;
                }
            }
            for e in NPOL + k_top..NPOL + full {
                self.re[e] = 0.0;
                self.im[e] = 0.0;
            }
            self.nk = full.max(k_top);
            self.n = (NPOL + self.nk + 3) & !3;
            self.retune(self.cents_applied);
        }
        self.on = true;
        self.note = note;
        self.held = true;
        self.sost = false;
        self.age = age;
        self.u = p.u;
        for e in 0..NPOL + self.nk {
            let (k, pol) = if e < NPOL { (e + 1, true) } else { (e - NPOL + 1, false) };
            let s = (k as f64 * PI * p.beta).sin() * db(p.tilt * (k as f64).log2().min(5.0));
            self.gin[e] = if self.ratio[e] > 0.0 { if pol { s * p.pol_in } else { s } } else { 0.0 };
        }
        self.ph = Ph::Push;
        self.t = 0;
        self.push_len = p.push.max(2);
        self.df = (p.force - self.f) / self.push_len as f64;
        self.rel_r = p.r;
        self.dq = TWO_PI * p.fc / self.fs;
        self.q = (-self.dq).exp();
        self.nz_amp = p.noise * p.force;
        self.contact = p.contact;
        self.slip = p.slip.max(16.0);
        if fresh {
            self.free = 0.0;
        }
        self.rel_sig = p.rel_sig;
        self.tm = p.tm;
        self.glide = p.glide;
        self.glide_k = (-(TICK as f64) / (self.fs * 0.03)).exp();
        self.buzz = p.buzz;
        self.buzz_thr = (p.force * 0.15).max(1e-6);
        self.since = 0;
    }

    fn control_tick(&mut self, c: &TickCtx) {
        let mut tgt = c.mute_sig + (0.5 - self.timbre).max(0.0) * 30.0;
        if !self.held && !c.sustain && !self.sost {
            tgt += self.rel_sig;
        }
        if self.ph == Ph::Push {
            tgt += self.contact;
        }
        self.dsig += (tgt - self.dsig) * 0.07; // ~9 ms
        if (self.dsig - tgt).abs() < 1e-4 {
            self.dsig = tgt;
        }
        let vib = c.vib * (c.vib_depth + 50.0 * self.npress);
        let cents = c.cents + 100.0 * self.nbend + vib + self.glide + self.tm + c.drift * self.u;
        self.glide *= self.glide_k;
        if self.ph != Ph::Push {
            self.tm *= 0.998; // ~0.33 s: follows the string's energy
        }
        if (cents - self.cents_applied).abs() > 0.02 {
            self.retune(cents);
        } else if (self.dsig - self.dsig_applied).abs() > 1e-9 {
            self.rebuild();
        }
        if self.ph == Ph::Idle {
            self.since += TICK;
            if self.since > 1024 {
                while self.nk > 1 {
                    let e = NPOL + self.nk - 1;
                    let m2 = self.re[e] * self.re[e] + self.im[e] * self.im[e];
                    if m2 * self.wout[e] * self.wout[e] > 1e-12 {
                        break;
                    }
                    self.re[e] = 0.0;
                    self.im[e] = 0.0;
                    self.nk -= 1;
                }
                self.n = (NPOL + self.nk + 3) & !3;
                if self.env < 3e-7 && self.since > 4096 {
                    self.on = false;
                    self.held = false;
                }
            }
        }
    }

    #[inline]
    fn process(&mut self, nz: f64) -> f64 {
        match self.ph {
            Ph::Push => {
                self.f += self.df;
                self.t += 1;
                if self.contact > 0.0 {
                    self.free -= self.free * 0.02;
                }
                self.nz_env = self.t as f64 / self.push_len as f64;
                if self.t >= self.push_len {
                    self.fs0 = self.f * (1.0 - self.rel_r);
                    self.fn0 = self.f * self.rel_r;
                    self.tt = 0.0;
                    self.e = 1.0;
                    self.tn = 0.0;
                    self.en = 1.0;
                    self.free0 = self.free;
                    self.since_rel = 0.0;
                    self.ph = Ph::Rel;
                }
            }
            Ph::Rel => {
                // Flesh rolls off at its own cutoff; the nail lets go within a few samples.
                self.tt += self.dq;
                self.e *= self.q;
                self.tn += 2.0;
                self.en *= 0.135_335_28;
                self.f = self.fs0 * (1.0 + self.tt) * self.e + self.fn0 * (1.0 + self.tn) * self.en;
                self.nz_env *= 0.992;
                if self.tt > 40.0 {
                    self.f = 0.0;
                    self.nz_env = 0.0;
                    self.ph = Ph::Idle;
                }
            }
            Ph::Idle => {}
        }
        let f = self.f + nz * self.nz_amp * self.nz_env;
        self.imp = self.f_prev - f;
        self.f_prev = f;
        // While the finger pushes, the string only bends: what the overtones receive is the force that
        // is let go, all of them at once, each in its own measured phase.
        let f = if self.ph == Ph::Rel { self.imp } else { 0.02 * nz * self.nz_amp * self.nz_env };
        let n = self.n;
        let (re, im) = (&mut self.re[..n], &mut self.im[..n]);
        let (cr, ci, gin, wout, pc, ps) = (&self.cr[..n], &self.ci[..n], &self.gin[..n], &self.wout[..n], &self.pc[..n], &self.ps[..n]);
        let (sa, sb) = (&self.sa[..n], &self.sb[..n]);
        let (mut acc, mut sid) = ([0.0f64; 4], [0.0f64; 4]);
        let mut e = 0;
        while e + 4 <= n {
            for j in 0..4 {
                let i = e + j;
                let g = gin[i] * f;
                let r = cr[i] * re[i] - ci[i] * im[i] + g * pc[i];
                let q = ci[i] * re[i] + cr[i] * im[i] + g * ps[i];
                re[i] = r;
                im[i] = q;
                acc[j] += wout[i] * q;
                sid[j] += wout[i] * (sa[i] * q + sb[i] * r);
            }
            e += 4;
        }
        if self.ph != Ph::Push && self.free < 1.0 {
            self.since_rel += 1.0;
            let x = (self.since_rel / self.slip).min(1.0);
            self.free = self.free0 + (1.0 - self.free0) * 0.5 * (1.0 - (PI * x).cos());
        }
        let mut out = ((acc[0] + acc[1]) + (acc[2] + acc[3])) * self.free;
        self.side = ((sid[0] + sid[1]) + (sid[2] + sid[3])) * self.free;
        if self.buzz > 0.0 {
            // The string grazes a disc, lever or fret once its excursion passes the gap.
            let b = (out.abs() - self.buzz_thr).max(0.0);
            out += self.buzz * 3.0 * (b - self.buzz_prev);
            self.buzz_prev = b;
        }
        self.env += (out.abs() - self.env) * 0.002;
        out
    }
}

// ---------------------------------------------------------------------------
// Body: modes with a shape along the bridge and a gain to each microphone
// ---------------------------------------------------------------------------

const MAXM: usize = 24;
const DLEN: usize = 256;

struct Body {
    m: usize,
    b0: [f64; MAXM],
    a1: [f64; MAXM],
    a2: [f64; MAXM],
    x1: [f64; MAXM],
    x2: [f64; MAXM],
    y1: [f64; MAXM],
    y2: [f64; MAXM],
    gl: [f64; MAXM],
    gr: [f64; MAXM],
    bs: [f64; MAXM],
    dl: f64,
    dr: f64,
    line_l: [f64; DLEN],
    line_r: [f64; DLEN],
    pos: usize,
    del_l: f64,
    del_r: f64,
    rattle: f64,
    rattle_prev: f64,
    hp_x: f64,
    hp_y: f64,
    hp_k: f64,
}

impl Body {
    fn new() -> Self {
        Self {
            m: 0,
            b0: [0.0; MAXM],
            a1: [0.0; MAXM],
            a2: [0.0; MAXM],
            x1: [0.0; MAXM],
            x2: [0.0; MAXM],
            y1: [0.0; MAXM],
            y2: [0.0; MAXM],
            gl: [0.0; MAXM],
            gr: [0.0; MAXM],
            bs: [0.0; MAXM],
            dl: 0.0,
            dr: 0.0,
            line_l: [0.0; DLEN],
            line_r: [0.0; DLEN],
            pos: 0,
            del_l: 0.0,
            del_r: 0.0,
            rattle: 0.0,
            rattle_prev: 0.0,
            hp_x: 0.0,
            hp_y: 0.0,
            hp_k: 0.997,
        }
    }

    /// `size` scales mode frequencies, `qs` their Q, `res` their level.
    fn set(&mut self, fit: &Fit, fs: f64, size: f64, qs: f64, res: f64, width: f64, wear: &Wear) {
        let ls = wear.level(WearDomain::Structure);
        self.m = fit.modes.len().min(MAXM);
        for (i, md) in fit.modes.iter().take(MAXM).enumerate() {
            let (mut f, mut q) = (md[0] * size, md[1] * qs);
            let mut g = res;
            if ls > 0.0 {
                // Open seams and cracks: modes drift, lose Q, some lose their grip on the air.
                f *= 1.0 + 0.07 * ls * wear.part(i as u32, 61);
                q *= 1.0 - 0.6 * ls * (0.5 + 0.5 * wear.part(i as u32, 62).abs());
                g *= 1.0 - 0.5 * wear.fault(i as u32, 63, WearDomain::Structure, 0.5);
            }
            let w = TWO_PI * f.min(0.45 * fs) / fs;
            let al = w.sin() / (2.0 * q.max(0.7));
            self.b0[i] = al / (1.0 + al);
            self.a1[i] = -2.0 * w.cos() / (1.0 + al);
            self.a2[i] = (1.0 - al) / (1.0 + al);
            // Microphone spacing: together they hear the same mix of modes, apart their own.
            let mid = 0.5 * (md[2] + md[3]);
            self.gl[i] = (mid + width * (md[2] - mid)) * g;
            self.gr[i] = (mid + width * (md[3] - mid)) * g;
            self.bs[i] = md[4];
        }
        self.dl = fit.dl;
        self.dr = fit.dr;
        let d = fit.tau * fs * width;
        self.del_l = (-d).max(0.0).min(DLEN as f64 - 4.0);
        self.del_r = d.max(0.0).min(DLEN as f64 - 4.0);
        self.rattle = ls * ls;
        self.hp_k = 1.0 - TWO_PI * 20.0 / fs;
    }

    fn reset(&mut self) {
        self.x1 = [0.0; MAXM];
        self.x2 = [0.0; MAXM];
        self.y1 = [0.0; MAXM];
        self.y2 = [0.0; MAXM];
        self.line_l = [0.0; DLEN];
        self.line_r = [0.0; DLEN];
        self.rattle_prev = 0.0;
        self.hp_x = 0.0;
        self.hp_y = 0.0;
    }

    /// The bridge force without its slowly released static load.
    #[inline]
    fn ac(&mut self, s0: f64) -> f64 {
        self.hp_y = self.hp_k * (self.hp_y + s0 - self.hp_x);
        self.hp_x = s0;
        self.hp_y
    }

    #[inline]
    fn tap(line: &[f64; DLEN], pos: usize, d: f64) -> f64 {
        let i = d as usize;
        let fr = d - i as f64;
        let a = line[(pos + DLEN - i) & (DLEN - 1)];
        if fr == 0.0 {
            return a;
        }
        a + (line[(pos + DLEN - i - 1) & (DLEN - 1)] - a) * fr
    }

    #[inline]
    fn process(&mut self, s0: f64, s1: f64, ac: f64) -> (f64, f64) {
        let (mut l, mut r) = (self.dl * ac, self.dr * ac);
        for i in 0..self.m {
            let x = s0 + self.bs[i] * s1;
            let y = self.b0[i] * (x - self.x2[i]) - self.a1[i] * self.y1[i] - self.a2[i] * self.y2[i];
            self.x2[i] = self.x1[i];
            self.x1[i] = x;
            self.y2[i] = self.y1[i];
            self.y1[i] = y;
            l += self.gl[i] * y;
            r += self.gr[i] * y;
        }
        if self.rattle > 0.0 {
            // A loose brace or cracked top slaps once the plate moves far enough.
            let b = ((l + r).abs() - 0.02).max(0.0);
            let k = self.rattle * 1.5 * (b - self.rattle_prev);
            self.rattle_prev = b;
            l += k;
            r -= 0.6 * k;
        }
        self.pos = (self.pos + 1) & (DLEN - 1);
        self.line_l[self.pos] = l;
        self.line_r[self.pos] = r;
        (Self::tap(&self.line_l, self.pos, self.del_l), Self::tap(&self.line_r, self.pos, self.del_r))
    }
}

/// The plate above its first few modes: so many overlapping modes that only their density
/// and decay matter. A small lossless-mixing delay network (one mode per ~11 Hz) rings for a
/// fraction of a second after every pluck, which is the woody knock between the partials.
/// It is driven by the release impulse itself, the first wave to reach the bridge.
struct Diffuse {
    buf: [[f64; 1024]; 4],
    pos: usize,
    len: [usize; 4],
    g: [f64; 4],
    lp: [f64; 4],
    a: f64,
    /// Mass-controlled plate: its mobility falls with frequency.
    in_lp: f64,
    in_k: f64,
}

impl Diffuse {
    fn new(fs: f64, t60: f64) -> Self {
        let len = [351usize, 467, 583, 719].map(|l| ((l as f64 * fs / 48_000.0) as usize).clamp(8, 1023));
        Self { buf: [[0.0; 1024]; 4], pos: 0, len, g: len.map(|l| 10f64.powf(-3.0 * l as f64 / (t60 * fs))), lp: [0.0; 4], a: 0.55, in_lp: 0.0, in_k: 1.0 - (-TWO_PI * 3000.0 / fs).exp() }
    }
    fn reset(&mut self) {
        self.buf = [[0.0; 1024]; 4];
        self.lp = [0.0; 4];
        self.in_lp = 0.0;
    }
    #[inline]
    fn process(&mut self, x: f64) -> (f64, f64) {
        self.in_lp += self.in_k * (x - self.in_lp);
        let x = self.in_lp;
        let mut o = [0.0; 4];
        for i in 0..4 {
            let y = self.buf[i][(self.pos + 1024 - self.len[i]) & 1023];
            self.lp[i] += self.a * (y - self.lp[i]);
            o[i] = self.g[i] * self.lp[i];
        }
        // Hadamard mixing keeps the loop lossless apart from g and the lowpass.
        let (s0, s1, s2, s3) = (o[0] + o[1], o[0] - o[1], o[2] + o[3], o[2] - o[3]);
        let m = [0.5 * (s0 + s2), 0.5 * (s1 + s3), 0.5 * (s0 - s2), 0.5 * (s1 - s3)];
        for i in 0..4 {
            self.buf[i][self.pos] = x + m[i];
        }
        self.pos = (self.pos + 1) & 1023;
        (o[0] - o[2], o[1] - o[3])
    }
}

// ---------------------------------------------------------------------------
// Sympathetic strings
// ---------------------------------------------------------------------------

const NSYM: usize = 48;

struct Symp {
    n: usize,
    buf: Vec<f64>,
    off: [usize; NSYM],
    len: [usize; NSYM],
    pos: [usize; NSYM],
    d: [f64; NSYM],
    d_to: [f64; NSYM],
    g: [f64; NSYM],
    a: [f64; NSYM],
    lp: [f64; NSYM],
    u: [f64; NSYM],
    /// Natural (unpedalled) pitch and sounding pitch.
    nat: [u8; NSYM],
    midi: [f64; NSYM],
    busy: [bool; NSYM],
}

impl Symp {
    fn new(fs: f64, kind: PluckedKind) -> Self {
        let sp = kind.spec();
        let mut s = Self {
            n: 0,
            buf: Vec::new(),
            off: [0; NSYM],
            len: [0; NSYM],
            pos: [0; NSYM],
            d: [8.0; NSYM],
            d_to: [0.0; NSYM],
            g: [0.0; NSYM],
            a: [0.5; NSYM],
            lp: [0.0; NSYM],
            u: [0.0; NSYM],
            nat: [0; NSYM],
            midi: [0.0; NSYM],
            busy: [false; NSYM],
        };
        let mut total = 0;
        let mut add = |s: &mut Self, note: u8, u: f64| {
            if s.n < NSYM {
                let i = s.n;
                let len = (fs / (440.0 * 2f64.powf((note as f64 - 69.0 - 2.5) / 12.0))) as usize + 8;
                s.nat[i] = note;
                s.midi[i] = note as f64;
                s.u[i] = u;
                s.off[i] = total;
                s.len[i] = len;
                total += len;
                s.n += 1;
            }
        };
        if kind.is_harp() {
            for note in sp.lo.max(24)..=sp.hi {
                if [0, 2, 4, 5, 7, 9, 11].contains(&(note % 12)) {
                    add(&mut s, note, 2.0 * (note - sp.lo) as f64 / (sp.hi - sp.lo) as f64 - 1.0);
                }
            }
        } else {
            for (i, &note) in GUITAR_OPEN.iter().enumerate() {
                add(&mut s, note, 2.0 * i as f64 / 5.0 - 1.0);
            }
        }
        s.buf = vec![0.0; total];
        s
    }

    /// Tune string `i` to `hz` with a loss taken from the instrument's string law.
    fn tune(&mut self, i: usize, hz: f64, fs: f64, loss_db_s: f64) {
        let a = 0.75;
        self.a[i] = a;
        self.d_to[i] = (fs / hz - (1.0 - a) / a).clamp(2.0, self.len[i] as f64 - 3.0);
        if self.d[i] == 8.0 || self.busy[i] {
            self.d[i] = self.d_to[i];
        }
        self.g[i] = 10f64.powf(-loss_db_s / (20.0 * hz)).min(0.9999);
    }

    fn clear(&mut self, i: usize) {
        self.buf[self.off[i]..self.off[i] + self.len[i]].fill(0.0);
        self.lp[i] = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f64) -> (f64, f64) {
        let (mut s0, mut s1) = (0.0, 0.0);
        for i in 0..self.n {
            if self.busy[i] {
                continue;
            }
            let (off, len, pos) = (self.off[i], self.len[i], self.pos[i]);
            if self.d[i] != self.d_to[i] {
                let e = self.d_to[i] - self.d[i];
                self.d[i] = if e.abs() < 1e-4 { self.d_to[i] } else { self.d[i] + e * 0.002 };
            }
            let di = self.d[i] as usize;
            let fr = self.d[i] - di as f64;
            let mut j = pos + len - di;
            if j >= len {
                j -= len;
            }
            let k = if j == 0 { len - 1 } else { j - 1 };
            let y = self.buf[off + j] + (self.buf[off + k] - self.buf[off + j]) * fr;
            self.lp[i] += self.a[i] * (y - self.lp[i]);
            let o = self.g[i] * self.lp[i];
            self.buf[off + pos] = x + o;
            self.pos[i] = if pos + 1 == len { 0 } else { pos + 1 };
            s0 += o;
            s1 += self.u[i] * o;
        }
        (s0, s1)
    }
}

/// Bow-less string noise: a finger sliding along a wound string or lifting off it.
struct Squeak {
    env: f64,
    k: f64,
    y1: f64,
    y2: f64,
    a1: f64,
    a2: f64,
}

impl Squeak {
    fn new() -> Self {
        Self { env: 0.0, k: 0.999, y1: 0.0, y2: 0.0, a1: 0.0, a2: 0.0 }
    }
    fn trigger(&mut self, fs: f64, amp: f64, hz: f64, secs: f64) {
        let w = TWO_PI * hz / fs;
        let r = 1.0 - PI * hz / (6.0 * fs);
        self.a1 = 2.0 * r * w.cos();
        self.a2 = -r * r;
        self.env = self.env.max(amp);
        self.k = (-1.0 / (secs * fs)).exp();
    }
    #[inline]
    fn process(&mut self, nz: f64) -> f64 {
        if self.env < 1e-9 {
            return 0.0;
        }
        let y = nz * self.env * (1.0 - self.k) * 40.0 + self.a1 * self.y1 + self.a2 * self.y2;
        self.y2 = self.y1;
        self.y1 = y;
        self.env *= self.k;
        y - self.y2
    }
}

/// Pedal / lever offset (semitones) of a natural pitch class in key `k` (-7 flats .. +7 sharps).
fn pedal(pc: u8, k: i32) -> i32 {
    const SHARPS: [u8; 7] = [5, 0, 7, 2, 9, 4, 11];
    let i = SHARPS.iter().position(|&p| p == pc).unwrap_or(0) as i32;
    if k > i {
        1
    } else if -k > 6 - i {
        -1
    } else {
        0
    }
}

pub struct PluckedSynth {
    fs: f64,
    kind: PluckedKind,
    pub params: PluckedParams,
    cv: [f64; NC],
    cs: [f64; NC],
    voices: Vec<Voice>,
    age: u64,
    body: Body,
    body_key: [f64; 5],
    symp: Symp,
    diffuse: Diffuse,
    squeak: Squeak,
    amb: StageAmbience,
    amb_key: [f64; 4],
    dc_l: DcBlocker,
    dc_r: DcBlocker,
    rng: Rng,
    wear: Wear,
    /// Wear target; `wear` follows it over a fraction of a second so live changes do not step.
    wear_to: Wear,
    bend: f64,
    bend_cur: f64,
    bend_range: f64,
    micro: [f64; 12],
    pressure: f64,
    lfo: f64,
    drift: f64,
    tick_left: usize,
    sost_down: bool,
    last_fret: [f64; 6],
    /// The wooden knock of each analysed note (its body modes), with the pluck force that rang it.
    knocks: Vec<(f64, Bank, f64)>,
    /// The wood takes a moment to move: fade-in of each knock, 0..1.
    moved: Vec<f64>,
    /// Knocks waiting for their finger to let go: samples, bank, pluck force dB, whole or one sixth.
    waiting: Vec<(usize, usize, f64, bool)>,
}

impl PluckedSynth {
    pub fn new(fs: f64, kind: PluckedKind, seed: u64) -> Self {
        let nv = if kind.is_harp() { 48 } else { 6 };
        let cv = defaults(kind);
        let mut s = Self {
            fs,
            kind,
            params: PluckedParams::for_kind(kind),
            cv,
            cs: cv,
            voices: (0..nv).map(|_| Voice::new(fs)).collect(),
            age: 0,
            body: Body::new(),
            body_key: [f64::NAN; 5],
            symp: Symp::new(fs, kind),
            diffuse: Diffuse::new(fs, kind.spec().diffuse_t60),
            squeak: Squeak::new(),
            amb: StageAmbience::new(fs),
            amb_key: [f64::NAN; 4],
            dc_l: DcBlocker::new(fs, 12.0),
            dc_r: DcBlocker::new(fs, 12.0),
            rng: Rng::new(seed),
            wear: Wear::default(),
            wear_to: Wear::default(),
            bend: 0.0,
            bend_cur: 0.0,
            bend_range: 2.0,
            micro: [0.0; 12],
            pressure: 0.0,
            lfo: 0.0,
            drift: 0.0,
            tick_left: 0,
            sost_down: false,
            last_fret: [0.0; 6],
            knocks: Vec::new(),
            moved: Vec::new(),
            waiting: Vec::with_capacity(64),
        };
        let id = kind as usize;
        for &(hm, _) in partials::table(kind) {
            let force = s.pluck_cfg(hm as u8, 90.0 / 127.0, guitar_string(hm), hm - guitar_open(hm)).force;
            for b in Bank::load(crate::modal_bank::KNOCKS, id, hm as usize, 1.0, 1.0, 0.0, fs) {
                s.knocks.push((hm, b, force));
                s.moved.push(0.0);
            }
        }
        s.configure_body();
        s.tune_symp();
        s
    }

    /// Book the body knock for the moment the finger lets go.
    fn knock(&mut self, p: &Pluck) {
        let near = (0..self.knocks.len()).min_by(|&a, &b| (self.knocks[a].0 - p.hm).abs().total_cmp(&(self.knocks[b].0 - p.hm).abs()));
        if let Some(i) = near {
            if self.waiting.len() < 16 {
                self.waiting.push((p.push.max(2), i, 20.0 * (p.force / self.knocks[i].2).max(1e-4).log10() + 12.0 * (p.thump - defaults(self.kind)[C::Thump as usize]), true));
            }
        }
    }

    pub fn set_kind(&mut self, kind: PluckedKind) {
        let seed = self.rng.next_u64();
        let wear = self.wear;
        let a4 = self.params.tuning_hz;
        *self = Self::new(self.fs, kind, seed);
        self.params.tuning_hz = a4;
        PmsInstrument::set_wear(self, wear);
    }

    pub fn params_mut(&mut self) -> &mut PluckedParams {
        &mut self.params
    }

    fn table(&self) -> (&'static [C], &'static [ControlSpec]) {
        if self.kind.is_harp() { (HARP_WHICH, CONTROLS) } else { (GUITAR_WHICH, GUITAR_CONTROLS) }
    }

    fn configure_body(&mut self) {
        let c = &self.cs;
        let key = [c[C::BodySize as usize], c[C::BodyDamp as usize], c[C::BodyRes as usize] * self.params.body_resonance, c[C::Spread as usize], self.wear.amount];
        if key == self.body_key {
            return;
        }
        self.body_key = key;
        let size = 2f64.powf((0.5 - key[0]) * 0.8);
        let qs = 2f64.powf((0.5 - key[1]) * 2.5);
        let res = (2.0 * key[2]).powf(1.6);
        let width = 2.0 * key[3];
        self.body.set(self.kind.spec().fit, self.fs, size, qs, res, width, &self.wear);
        let dry = self.wear.level(WearDomain::Structure);
        for (_, b, _) in &mut self.knocks {
            b.shape(Shape { tune: size, t60: qs * (1.0 - 0.5 * dry), t60_tilt: 1.0, detune: dry, seed: self.wear.seed }, 0.0);
        }
    }

    fn apply_wear(&mut self) {
        self.body_key[4] = f64::NAN;
        self.configure_body();
        self.tune_symp();
    }

    fn pitch_hz(&self, midi: f64, part: u32) -> f64 {
        let fit = self.kind.spec().fit;
        let mut cents = lerp_pairs(fit.stretch, midi, false) + self.micro[(midi.round() as i64).rem_euclid(12) as usize];
        let lt = self.wear.level(WearDomain::Tuning);
        if lt > 0.0 {
            // Slipped pins and pegs: every string sits a little off, some badly.
            cents += lt * (14.0 * self.wear.part_gauss(part, 41) + 45.0 * self.wear.fault(part, 42, WearDomain::Tuning, 0.12) * self.wear.part(part, 43).signum());
        }
        self.params.tuning_hz * 2f64.powf((midi - 69.0) / 12.0 + cents / 1200.0)
    }

    fn pedal_key(&self) -> i32 {
        (self.cv[C::PedalKey as usize] * 14.0).round() as i32 - 7
    }

    fn tune_symp(&mut self) {
        let fit = self.kind.spec().fit;
        let key = if self.kind.is_harp() { self.pedal_key() } else { 0 };
        for i in 0..self.symp.n {
            let nat = self.symp.nat[i];
            let midi = nat as f64 + if self.kind.is_harp() { pedal(nat % 12, key) as f64 } else { 0.0 };
            let hz = self.pitch_hz(midi, midi as u32);
            let loss = lerp(fit.an, fit.d0, midi) + lerp(fit.an, fit.d1, midi) * hz / 1000.0;
            self.symp.midi[i] = midi;
            self.symp.tune(i, hz, self.fs, loss);
        }
        self.refresh_busy();
    }

    /// A string that is being played is not also a sympathetic string.
    fn refresh_busy(&mut self) {
        for i in 0..self.symp.n {
            let busy = if self.kind.is_harp() {
                self.voices.iter().any(|v| v.on && (v.note as f64 - self.symp.midi[i]).abs() < 0.5)
            } else {
                self.voices[i].on
            };
            if busy && !self.symp.busy[i] {
                self.symp.clear(i);
            }
            self.symp.busy[i] = busy;
        }
    }

    fn choose_string(&self, note: u8) -> usize {
        let pos = self.cv[C::Position as usize] * 12.0;
        let mut best = (f64::INFINITY, 0);
        for (s, &open) in GUITAR_OPEN.iter().enumerate() {
            let fret = note as f64 - open as f64;
            let v = &self.voices[s];
            let mut cost = (fret - pos).abs();
            if fret < 0.0 {
                cost += 40.0 - fret;
            } else if fret > 19.0 {
                cost += 20.0 + fret;
            }
            if v.on && v.note == note {
                cost -= 30.0;
            } else if v.on && v.held {
                // A slur stays on the string that is sounding; otherwise leave it ringing.
                cost += if self.cv[C::Legato as usize] >= 0.25 && (note as f64 - v.note as f64).abs() <= 5.0 { -4.0 } else { 6.0 };
            }
            if cost < best.0 {
                best = (cost, s);
            }
        }
        best.1
    }

    /// Where the hand plucks by default. On the guitar it stays in place while the string gets shorter.
    fn home_beta(&self, fit: &Fit, hm: f64) -> f64 {
        if self.kind.is_guitar() {
            let open = guitar_open(hm);
            lerp(fit.an, fit.beta, open) * 2f64.powf((hm - open).clamp(0.0, 24.0) / 12.0)
        } else {
            lerp(fit.an, fit.beta, hm)
        }
        .min(0.5)
    }

    /// Resolve tables, controls and wear into one pluck.
    fn pluck_cfg(&self, note: u8, vel: f64, string: usize, fret: f64) -> Pluck {
        let sp = self.kind.spec();
        let fit = sp.fit;
        let (cv, w, pr) = (&self.cv, &self.wear, &self.params);
        let c = |x: C| cv[x as usize];
        let m = note as f64;
        let part = note as u32;
        // Harmonic: the finger rests on node 1/n of a string n times longer.
        let hq = c(C::Harmonic);
        let harm = if hq < 0.125 { 1.0 } else { (2.0 + ((hq - 0.125) * 4.57).floor()).min(5.0) };
        let hm = m - 12.0 * harm.log2();
        let f0 = self.pitch_hz(m, part);
        let mut beta = if self.kind.is_guitar() && c(C::Position) <= 0.0 {
            // first position: the string this pitch was measured on, whichever is free
            self.home_beta(fit, hm)
        } else if self.kind.is_guitar() {
            lerp(fit.an, fit.beta, GUITAR_OPEN[string] as f64) * 2f64.powf(fret.clamp(0.0, 24.0) / 12.0)
        } else {
            lerp(fit.an, fit.beta, hm)
        };
        beta *= 2f64.powf((c(C::PluckPos) - 0.5) * 2.4);
        if pr.pluck_position > 0.0 {
            beta = pr.pluck_position;
        }
        let beta = (beta.min(0.5) * harm).clamp(0.02, 0.98);
        let u = if self.kind.is_guitar() { 2.0 * string as f64 / 5.0 - 1.0 } else { (2.0 * (m - sp.lo as f64) / (sp.hi - sp.lo) as f64 - 1.0).clamp(-1.1, 1.1) };
        let (soft, stroke, age) = (c(C::Soft), c(C::Stroke), c(C::Age));
        let (le, ll, ln) = (w.level(WearDomain::Exciter), w.level(WearDomain::Loss), w.level(WearDomain::Noise));
        let mut fc = lerp(fit.an, fit.fc, hm)
            * vel.powf(fit.kap)
            * 2f64.powf((c(C::Hardness) - 0.5) * 3.0 + (c(C::Bright) - 0.5) + (0.5 - pr.finger_softness) * 2.0)
            * (1.0 - (1.0 - sp.soft_fc) * soft)
            * (1.0 - 0.15 * stroke);
        let mut r_db = lerp(fit.an, fit.r, hm) + fit.rv * (vel - 0.7) + (c(C::Hardness) - 0.5) * 16.0 + (c(C::Nail) - 0.5) * 30.0 + sp.soft_r * soft - 10.0 * age;
        let mut f_db = lerp(fit.an, fit.l0, hm) + fit.gam * 20.0 * (vel / 0.7).log10() + sp.soft_db * soft + sp.gain_db + 1.5 * stroke - 4.0 * (harm - 1.0).min(1.0);
        let dec = 2f64.powf((0.5 - c(C::Decay)) * 3.0);
        // Voicing (Pianoteq CC70): damping of everything above the fundamental, 3.5x either way.
        let voi = 3.5f64.powf((0.5 - c(C::Voicing)) * 2.0);
        let br = 2f64.powf((0.5 - c(C::Bright)) * 2.0) * (1.0 + 5.0 * age) * voi;
        let mut d0 = lerp(fit.an, fit.d0, hm) * dec * (1.0 + 0.6 * age);
        let mut d1 = lerp(fit.an, fit.d1, hm) * dec * br;
        let mut d2 = fit.d2 * dec * br;
        let mut falsity = 0.6 * age * age;
        let mut noise = 0.004 * (c(C::Noise) / 0.2).powi(2) * pr.mechanical_noise;
        let mut buzz = c(C::Buzz).powi(2);
        if self.kind.is_harp() {
            // Open (flat) strings ring a little longer than strings stopped by one or two discs.
            let key = self.pedal_key();
            let alt = (0..12u8)
                .filter(|pc| [0, 2, 4, 5, 7, 9, 11].contains(pc))
                .find(|&pc| (pc as i32 + pedal(pc, key)).rem_euclid(12) == (note % 12) as i32)
                .map_or(if [1, 3, 6, 8, 10].contains(&(note % 12)) { 1 } else { 0 }, |pc| pedal(pc, key));
            d0 *= 1.0 + 0.12 * alt as f64;
            d1 *= 1.0 + 0.12 * alt as f64;
        }
        if le > 0.0 {
            // Worn nails, hard calluses: duller, less even release.
            fc *= 1.0 - 0.45 * le * (0.7 + 0.3 * w.part(part, 11));
            r_db -= 8.0 * le;
            f_db += 3.0 * le * w.part(part, 13);
        }
        if ll > 0.0 {
            // Dead strings lose their top; a few go false.
            let k = 1.0 + ll * (2.0 + 2.0 * w.part(part, 21).abs());
            d0 *= 1.0 + 0.8 * ll;
            d1 *= k;
            d2 *= k;
            falsity += 0.3 * ll + 1.5 * w.fault(part, 22, WearDomain::Loss, 0.3);
        }
        if ln > 0.0 {
            buzz += ln * (0.2 + 1.2 * w.fault(part, 31, WearDomain::Noise, 0.5));
            noise *= 1.0 + 6.0 * ln;
        }
        let inh = lerp_pairs(fit.inh, hm, true) * harm * harm;
        let push_ms = sp.push_ms.max(350.0 / f0) * 2f64.powf((c(C::Attack) - 0.5) * 4.0);
        let rel = c(C::Release);
        Pluck {
            tab: partials::table(self.kind),
            hm,
            law: [lerp(fit.an, fit.d0, hm), lerp(fit.an, fit.d1, hm), fit.d2, fit.c0 * 2f64.powf(fit.ck * (hm - 60.0) / 12.0), lerp(fit.an, fit.df, hm)],
            f0,
            cents: 100.0 * self.bend_cur,
            inh,
            beta,
            fc: fc.clamp(20.0, 0.4 * self.fs),
            r: db(r_db).min(1.0),
            force: db(f_db),
            push: (push_ms * 0.001 * self.fs) as usize,
            d0,
            d1,
            d2,
            pol_in: 2f64.powf((c(C::Angle) - 0.5) * 5.0) * (1.0 - 0.6 * stroke),
            pol_out: lerp(fit.an, fit.pa, hm),
            df: lerp(fit.an, fit.df, hm) * dec,
            pol_loss: fit.pl,
            pol_det: sp.pol_det,
            couple: fit.c0 * 2f64.powf(fit.ck * (hm - 60.0) / 12.0) * dec,
            voi,
            voi_add: 14.0 * (voi - 1.0).max(0.0) * dec,
            fit,
            u,
            noise,
            tm: (sp.tm_cents * vel * vel * 65.4 / f0).min(8.0),
            contact: 60.0,
            // about 12 ms in the references; quicker for hard plucks, a nail or a sharp attack
            slip: 0.012 * self.fs * 2f64.powf((0.5 - c(C::Attack)) * 3.0 + (0.5 - c(C::Nail)) * 1.5 + (0.7 - vel) * 0.5),
            rel_sig: if rel >= 0.98 { 0.0 } else { 6.91 / (0.03 * 2f64.powf(8.0 * rel)) },
            buzz,
            falsity,
            tilt: lerp_pairs(fit.tilt, 127.0 * vel, false),
            plain_beta: self.home_beta(fit, hm),
            plain_fc: lerp(fit.an, fit.fc, hm) * 0.709f64.powf(fit.kap),
            plain_r: db(lerp(fit.an, fit.r, hm)).min(1.0),
            plain_force: db(lerp(fit.an, fit.l0, hm) + sp.gain_db),
            glide: 0.0,
            thump: c(C::Thump),
            seed: part,
        }
    }

    pub fn note_on(&mut self, note: u8, velocity: u8) {
        if velocity == 0 {
            self.note_off(note);
            return;
        }
        let vel = (velocity as f64 / 127.0).clamp(0.02, 1.0);
        self.age = self.age.wrapping_add(1);
        let age = self.age;
        if self.kind.is_harp() {
            let cfg = self.pluck_cfg(note, vel, 0, 0.0);
            let i = self.voices.iter().position(|v| v.on && v.note == note).or_else(|| self.voices.iter().position(|v| !v.on)).unwrap_or_else(|| {
                // Steal the quietest string.
                let mut b = (f64::INFINITY, 0);
                for (i, v) in self.voices.iter().enumerate() {
                    if v.env < b.0 {
                        b = (v.env, i);
                    }
                }
                self.voices[b.1].kill();
                b.1
            });
            let same = self.voices[i].on;
            self.knock(&cfg);
            self.voices[i].pluck(&cfg, note, !same, age);
        } else {
            let s = self.choose_string(note);
            let fret = note as f64 - GUITAR_OPEN[s] as f64;
            let mut cfg = self.pluck_cfg(note, vel, s, fret);
            let lg = self.cv[C::Legato as usize];
            let sq = self.cv[C::Squeak as usize].powf(2.5);
            let v = &self.voices[s];
            let shift = (fret - self.last_fret[s]).abs();
            let same = v.on && v.note == note;
            if v.on && v.held && !same && lg >= 0.25 && v.env > 1e-5 {
                // Slur on one string: the left hand changes the length, the right hand rests.
                cfg.glide = 100.0 * (v.note as f64 - note as f64) + v.glide;
                cfg.cents += cfg.glide;
                cfg.contact = 0.0;
                cfg.slip = 0.002 * self.fs;
                cfg.tm = 0.0;
                if lg >= 0.75 {
                    cfg.force *= 0.03;
                    cfg.push = (0.02 * self.fs) as usize;
                    self.squeak.trigger(self.fs, 0.5 * sq * shift.min(7.0), 2600.0, 0.07);
                } else {
                    cfg.force *= if note > v.note { 0.3 } else { 0.22 };
                    cfg.push = (0.003 * self.fs) as usize;
                    cfg.fc *= 0.6;
                }
                let slide = lg >= 0.75;
                let v = &mut self.voices[s];
                v.pluck(&cfg, note, true, age);
                v.glide_k = (-(TICK as f64) / (self.fs * if slide { 0.045 } else { 0.004 })).exp();
                self.knock(&cfg);
            } else {
                if v.on && !same && shift > 0.5 {
                    // The left hand shifts along a string that is still under the finger.
                    self.squeak.trigger(self.fs, if s < 3 { 0.5 } else { 0.12 } * sq * shift.min(7.0), 3100.0, 0.05);
                } else if fret > 0.5 {
                    // A fingertip landing on the fingerboard.
                    self.squeak.trigger(self.fs, 0.25 * sq, 1400.0, 0.008);
                }
                self.knock(&cfg);
                self.voices[s].pluck(&cfg, note, !same, age);
            }
            self.voices[s].string = s;
            self.voices[s].fret = fret;
            self.last_fret[s] = fret;
        }
        self.refresh_busy();
    }

    pub fn note_off(&mut self, note: u8) {
        self.release(note, 0.5);
    }

    fn release(&mut self, note: u8, vel: f64) {
        let ring = self.cv[C::Sustain as usize] >= 0.5 || self.cv[C::Release as usize] >= 0.98;
        let mut any = false;
        for v in &mut self.voices {
            if v.on && v.note == note && v.held {
                v.held = false;
                // A quick release lands the finger harder: shorter damping.
                v.rel_sig *= 2f64.powf((vel - 0.5) * 1.5);
                any = any || !v.sost;
            }
        }
        if any && !ring && self.kind.is_guitar() {
            let sq = self.cv[C::Squeak as usize].powf(2.5);
            self.squeak.trigger(self.fs, 0.3 * sq, 1900.0, 0.012);
        }
    }

    pub fn control_change(&mut self, cc: u8, value: u8) {
        let x = value as f64 / 127.0;
        let (which, specs) = self.table();
        if let Some(i) = specs.iter().position(|c| c.cc == Some(cc)) {
            self.apply(which[i], x);
            return;
        }
        match cc {
            64 => self.cv[C::Sustain as usize] = x,
            66 => {
                self.sost_down = value >= 64;
                for v in &mut self.voices {
                    v.sost = self.sost_down && v.on && v.held;
                }
            }
            120 | 123 => self.panic(),
            _ => {}
        }
    }

    fn apply(&mut self, which: C, x: f64) {
        let x = x.clamp(0.0, 1.0);
        let old = self.cv[which as usize];
        self.cv[which as usize] = x;
        if which == C::PedalKey && (old * 14.0).round() != (x * 14.0).round() {
            self.tune_symp();
        }
    }

    pub fn panic(&mut self) {
        for v in &mut self.voices {
            v.kill();
        }
        self.body.reset();
        for i in 0..self.symp.n {
            self.symp.clear(i);
            self.symp.busy[i] = false;
        }
        self.squeak.env = 0.0;
        self.diffuse.reset();
        self.cv[C::Sustain as usize] = 0.0;
        self.sost_down = false;
    }

    fn tick(&mut self) {
        for c in [C::BodyRes, C::BodySize, C::BodyDamp, C::Spread, C::Volume, C::Room, C::Mute, C::Vibrato, C::Symp] {
            let i = c as usize;
            let d = self.cv[i] - self.cs[i];
            self.cs[i] = if d.abs() < 1e-4 { self.cv[i] } else { self.cs[i] + 0.12 * d };
        }
        if self.wear != self.wear_to {
            // Another individual instrument (seed) can only be swapped in at zero wear.
            let same = self.wear.seed == self.wear_to.seed;
            let to = if same { self.wear_to.amount } else { 0.0 };
            let d = to - self.wear.amount;
            self.wear.amount = if d.abs() < 0.004 { to } else { self.wear.amount + 0.004 * d.signum() };
            if same || self.wear.amount == 0.0 {
                self.wear.seed = self.wear_to.seed;
                self.wear.trim = self.wear_to.trim;
            }
            self.apply_wear();
        }
        self.configure_body();
        let p = &self.params;
        let key = [self.cs[C::Room as usize].max(p.reverb_amount / 0.8), p.room_size, p.reverb_damping, p.mic_spread];
        if key != self.amb_key {
            self.amb_key = key;
            self.amb.amount = 0.8 * key[0];
            self.amb.room_size = key[1];
            self.amb.damping = key[2];
            self.amb.mic_spread = key[3];
            self.amb.update();
        }
        self.bend_cur += (self.bend - self.bend_cur) * 0.35;
        if (self.bend - self.bend_cur).abs() < 1e-5 {
            self.bend_cur = self.bend;
        }
        let dt = TICK as f64 / self.fs;
        self.lfo = (self.lfo + TWO_PI * 5.6 * dt) % TWO_PI;
        let lt = self.wear.level(WearDomain::Tuning);
        if lt > 0.0 {
            self.drift = (self.drift + TWO_PI * 0.11 * dt) % TWO_PI;
        }
        let mute = self.cs[C::Mute as usize];
        let ctx = TickCtx {
            sustain: self.cv[C::Sustain as usize] >= 0.5,
            mute_sig: mute * mute * 70.0,
            cents: 100.0 * self.bend_cur,
            vib: self.lfo.sin(),
            vib_depth: 50.0 * (self.cs[C::Vibrato as usize] + self.pressure).min(1.5),
            drift: 6.0 * lt * self.drift.sin(),
        };
        let mut ended = false;
        for v in &mut self.voices {
            if v.on {
                v.control_tick(&ctx);
                ended |= !v.on;
            }
        }
        if ended {
            self.refresh_busy();
        }
    }

    pub fn render_stereo(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let len = out_l.len().min(out_r.len());
        let sp = self.kind.spec();
        let mut i = 0;
        while i < len {
            if self.tick_left == 0 {
                self.tick();
                self.tick_left = TICK;
            }
            let mut n = self.tick_left.min(len - i);
            let res_db = 32.0 * (2.0 * self.cs[C::BodyRes as usize] * self.params.body_resonance.max(1e-3)).max(1e-3).log10();
            let scatter = 0.06; // no two fingers land alike
            let mut w = 0;
            while w < self.waiting.len() {
                let (left, k, level, whole) = self.waiting[w];
                if left == 0 && whole && self.knocks[k].1.live {
                    // the wood is still moving: the next knock leans into it over 3 ms instead of jumping
                    self.waiting.swap_remove(w);
                    for q in 0..6 {
                        if self.waiting.len() < 64 {
                            self.waiting.push((1 + 24 * q, k, level - 15.56, false));
                        }
                    }
                } else if left == 0 {
                    let dice = std::array::from_fn(|d| if d < 3 { TWO_PI * self.rng.next_unipolar() } else { self.rng.next_bipolar() });
                    if !self.knocks[k].1.live {
                        self.moved[k] = 0.0;
                    }
                    self.knocks[k].1.strike(Colour { level: level + res_db, beta: 0.0, tilt: 0.0, high: 0.0, scatter, dice }, 1.0);
                    self.waiting.swap_remove(w);
                } else {
                    n = n.min(left);
                    w += 1;
                }
            }
            self.waiting.iter_mut().for_each(|w| w.0 -= n);
            let mut wood = [[0.0; TICK]; 2];
            let [wl, wr] = &mut wood;
            let grow = 1.0 / (0.003 * self.fs);
            for ((_, b, _), up) in self.knocks.iter_mut().zip(&mut self.moved).filter(|k| k.0 .1.live) {
                let mut one = [[0.0; TICK]; 2];
                let [l, r] = &mut one;
                b.run(n, l, r);
                for j in 0..n {
                    *up = (*up + grow).min(1.0);
                    let g = *up * *up * (3.0 - 2.0 * *up);
                    wl[j] += g * l[j];
                    wr[j] += g * r[j];
                }
            }
            let vol = (self.cs[C::Volume as usize] / 0.8).powi(2) * self.params.volume;
            let w_dif = if self.knocks.is_empty() { sp.diffuse } else { 0.0 } * (2.0 * self.cs[C::BodyRes as usize]).powf(1.6) * self.params.body_resonance;
            let w_sym = sp.symp * 1e-3 * (2.0 * self.cs[C::Symp as usize]).powi(2) * self.params.sympathetic;
            for j in i..i + n {
                let nz = self.rng.next_bipolar();
                let (mut s0, mut s1, mut imp, mut side) = (self.squeak.process(nz), 0.0, 0.0, 0.0);
                for v in &mut self.voices {
                    if v.on {
                        let f = v.process(nz);
                        s0 += f;
                        side += v.side;
                        s1 += v.u * f;
                        imp += v.imp;
                    }
                }
                let mut ac = self.body.ac(s0);
                if w_sym > 0.0 {
                    let (y0, y1) = self.symp.process(ac * w_sym);
                    s0 += y0;
                    s1 += y1;
                    ac += y0;
                }
                let (l, r) = self.body.process(s0, s1, ac);
                let (dl, dr) = self.diffuse.process(imp);
                let (l, r) = self.amb.process_stereo(l + w_dif * dl + side, r + w_dif * dr - side);
                out_l[j] = soft_limit((self.dc_l.process(l + wood[0][j - i]) * vol) as f32);
                out_r[j] = soft_limit((self.dc_r.process(r + wood[1][j - i]) * vol) as f32);
            }
            self.tick_left -= n;
            i += n;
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

impl PmsInstrument for PluckedSynth {
    fn note_on(&mut self, note: u8, velocity: u8) {
        PluckedSynth::note_on(self, note, velocity);
    }
    fn note_off(&mut self, note: u8) {
        PluckedSynth::note_off(self, note);
    }
    fn note_off_velocity(&mut self, note: u8, velocity: u8) {
        self.release(note, velocity as f64 / 127.0);
    }
    fn control_change(&mut self, cc: u8, value: u8) {
        PluckedSynth::control_change(self, cc, value);
    }
    fn pitch_bend(&mut self, value_14bit: u16) {
        self.bend = (value_14bit.min(16383) as f64 - 8192.0) / 8192.0 * self.bend_range;
    }
    fn set_bend_range(&mut self, semitones: f64) {
        let x = if self.bend_range > 0.0 { self.bend / self.bend_range } else { 0.0 };
        self.bend_range = semitones.clamp(0.0, 48.0);
        self.bend = x * self.bend_range;
    }
    fn channel_pressure(&mut self, v: f64) {
        self.pressure = v.clamp(0.0, 1.0);
    }
    fn poly_pressure(&mut self, note: u8, v: f64) {
        for vc in self.voices.iter_mut().filter(|vc| vc.on && vc.note == note) {
            vc.npress = v.clamp(0.0, 1.0);
        }
    }
    fn note_bend(&mut self, note: u8, semitones: f64) {
        for vc in self.voices.iter_mut().filter(|vc| vc.on && vc.note == note) {
            vc.nbend = semitones.clamp(-48.0, 48.0);
        }
    }
    fn note_timbre(&mut self, note: u8, v: f64) {
        for vc in self.voices.iter_mut().filter(|vc| vc.on && vc.note == note) {
            vc.timbre = v.clamp(0.0, 1.0);
        }
    }
    fn controls(&self) -> &'static [ControlSpec] {
        self.table().1
    }
    fn set_control(&mut self, id: &str, norm: f64) -> bool {
        let (which, specs) = self.table();
        match specs.iter().position(|c| c.id == id) {
            Some(i) => {
                self.apply(which[i], norm);
                true
            }
            None => false,
        }
    }
    fn get_control(&self, id: &str) -> Option<f64> {
        let (which, specs) = self.table();
        specs.iter().position(|c| c.id == id).map(|i| self.cv[which[i] as usize])
    }
    fn set_wear(&mut self, wear: Wear) {
        let playing = self.voices.iter().any(|v| v.on);
        self.wear_to = wear;
        if !playing {
            self.wear = wear;
            self.apply_wear();
        }
    }
    fn wear(&self) -> Wear {
        self.wear_to
    }
    fn set_tuning_hz(&mut self, a4: f64) {
        self.params.tuning_hz = a4.clamp(300.0, 600.0);
        self.tune_symp();
    }
    fn set_micro_tuning(&mut self, cents: [f64; 12]) {
        self.micro = cents;
        self.tune_symp();
    }
    fn panic(&mut self) {
        PluckedSynth::panic(self);
    }
    fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        self.render_stereo(out_l, out_r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 48_000.0;
    const KINDS: [PluckedKind; 4] = [PluckedKind::ConcertHarp, PluckedKind::CelticHarp, PluckedKind::ClassicalGuitar, PluckedKind::GuitarArpeggios];

    fn render(s: &mut PluckedSynth, secs: f64) -> (Vec<f32>, Vec<f32>) {
        let n = (secs * FS) as usize;
        let (mut l, mut r) = (vec![0f32; n], vec![0f32; n]);
        for (a, b) in l.chunks_mut(48).zip(r.chunks_mut(48)) {
            s.render_stereo(a, b);
        }
        assert!(l.iter().chain(&r).all(|x| x.is_finite() && x.abs() < 0.999), "non-finite or clipped output");
        (l, r)
    }

    fn rms(x: &[f32]) -> f64 {
        (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len().max(1) as f64).sqrt()
    }

    /// Frequency of the strongest component within +-3 % of `guess` (Hann-windowed DFT scan).
    fn peak_hz(x: &[f32], guess: f64) -> f64 {
        let n = x.len();
        let mag = |f: f64| {
            let w = TWO_PI * f / FS;
            let (mut re, mut im) = (0.0, 0.0);
            for (i, v) in x.iter().enumerate() {
                let h = 0.5 - 0.5 * (TWO_PI * i as f64 / n as f64).cos();
                re += h * *v as f64 * (w * i as f64).cos();
                im += h * *v as f64 * (w * i as f64).sin();
            }
            re * re + im * im
        };
        let (mut lo, mut hi) = (guess * 0.97, guess * 1.03);
        for _ in 0..4 {
            let step = (hi - lo) / 12.0;
            let best = (0..=12).map(|k| lo + step * k as f64).map(|f| (mag(f), f)).fold((0.0, guess), |a, b| if b.0 > a.0 { b } else { a }).1;
            lo = best - step;
            hi = best + step;
        }
        0.5 * (lo + hi)
    }

    /// Isolated steep edges, as the bench counts them.
    fn clicks(l: &[f32], r: &[f32]) -> usize {
        let m: Vec<f64> = l.iter().zip(r).map(|(a, b)| 0.5 * (*a as f64 + *b as f64)).collect();
        let d: Vec<f64> = m.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
        let mut c = vec![0.0; d.len() + 1];
        for i in 0..d.len() {
            c[i + 1] = c[i] + d[i];
        }
        let (mut last, mut n) = (0usize, 0);
        for i in 1..d.len().saturating_sub(2) {
            let mean = (c[(i + 240).min(d.len())] - c[i.saturating_sub(240)]) / 480.0;
            let bend = (m[i + 2] - 2.0 * m[i + 1] + m[i]).abs();
            if d[i] > 25.0 * mean && d[i] > 0.02 && bend > 0.02 && (n == 0 || i - last > 240) {
                n += 1;
                last = i;
            }
        }
        n
    }

    #[test]
    fn every_note_speaks_in_tune_at_pp_mf_ff() {
        for kind in KINDS {
            let sp = kind.spec();
            for note in sp.lo..=sp.hi {
                for vel in [30u8, 85, 122] {
                    if vel != 85 && (note - sp.lo) % 3 != 0 && note != sp.hi {
                        continue;
                    }
                    let mut s = PluckedSynth::new(FS, kind, 7);
                    s.note_on(note, vel);
                    let (l, r) = render(&mut s, 1.1);
                    assert!(rms(&l[2400..16800]) > 2e-4, "{kind:?} note {note} vel {vel} is silent");
                    assert_eq!(clicks(&l, &r), 0, "{kind:?} note {note} vel {vel} clicks");
                    // Tuning target: the reference instrument's own stretch (within 9 cents of 12-TET).
                    let target = s.pitch_hz(note as f64, note as u32);
                    assert!((1200.0 * (target / (440.0 * 2f64.powf((note as f64 - 69.0) / 12.0))).log2()).abs() < 9.0);
                    // Past the first half second the tension-modulation glide has settled. The top
                    // strings are measured sooner: they die within that time and leave only the
                    // sympathetic strings, which sit a few cents elsewhere on the stretch curve.
                    let from = if target > 900.0 { 4_800 } else { 24_000 };
                    let cents = 1200.0 * (peak_hz(&l[from..from + 28_800], target) / target).log2();
                    // reference strings each have their own few cents, and theirs is what we keep
                    assert!(cents.abs() < 16.0, "{kind:?} note {note} vel {vel}: {cents:.1} cents");
                }
            }
        }
    }

    #[test]
    fn controls_read_back_and_defaults_change_nothing() {
        for kind in KINDS {
            let play = |touch: bool| {
                let mut s = PluckedSynth::new(FS, kind, 3);
                if touch {
                    for c in s.controls() {
                        let v = s.get_control(c.id).unwrap();
                        assert!((0.0..=1.0).contains(&v));
                        assert!(s.set_control(c.id, v));
                        assert_eq!(s.get_control(c.id), Some(v));
                    }
                }
                s.note_on(60, 96);
                render(&mut s, 0.3).0
            };
            assert!(play(false) == play(true), "{kind:?}: set(get) is not a no-op");
            let s = PluckedSynth::new(FS, kind, 3);
            assert!(s.controls().len() >= 25 && !PluckedSynth::new(FS, kind, 3).set_control("nope", 0.5));
            // The Pianoteq CC map of the captures.
            for (cc, id) in [(67, "soft"), (70, "voicing"), (72, "release"), (73, "attack"), (74, "brightness"), (75, "decay")] {
                assert!(s.controls().iter().any(|c| c.cc == Some(cc) && c.id == id), "{kind:?}: CC {cc}");
            }
        }
    }

    #[test]
    fn zero_wear_is_bit_identical_and_wear_is_deterministic() {
        for kind in KINDS {
            let play = |w: Option<Wear>| {
                let mut s = PluckedSynth::new(FS, kind, 5);
                if let Some(w) = w {
                    PmsInstrument::set_wear(&mut s, w);
                }
                for (i, n) in [48u8, 60, 67].iter().enumerate() {
                    s.note_on(*n + if kind.is_guitar() { 0 } else { 5 }, 80 + 10 * i as u8);
                    render(&mut s, 0.1);
                }
                render(&mut s, 0.4).0
            };
            let mint = play(None);
            assert!(mint == play(Some(Wear::new(0.0, 99))), "{kind:?}: zero wear changes the sound");
            for a in [0.3, 1.0] {
                let w = play(Some(Wear::new(a, 4)));
                assert!(w != mint && w == play(Some(Wear::new(a, 4))), "{kind:?}: wear {a} inert or not repeatable");
                assert!(w != play(Some(Wear::new(a, 5))), "{kind:?}: the seed does not pick an instrument");
                assert!(rms(&w) > 1e-4, "{kind:?}: wear {a} killed the instrument");
            }
        }
    }

    #[test]
    fn bends_tunings_and_vibrato_move_the_pitch() {
        for kind in [PluckedKind::ConcertHarp, PluckedKind::ClassicalGuitar] {
            let cents = |f: &dyn Fn(&mut PluckedSynth)| {
                let mut s = PluckedSynth::new(FS, kind, 1);
                s.note_on(57, 80);
                f(&mut s);
                let base = s.pitch_hz(57.0, 57) * 2f64.powf(-s.micro[9] / 1200.0) * 440.0 / s.params.tuning_hz;
                let l = render(&mut s, 0.9).0;
                1200.0 * (peak_hz_wide(&l[19_200..], base) / base).log2()
            };
            assert!(cents(&|_| {}).abs() < 3.0);
            assert!((cents(&|s| PmsInstrument::pitch_bend(s, 16383)) - 200.0).abs() < 4.0, "{kind:?} bend up");
            assert!((cents(&|s| PmsInstrument::pitch_bend(s, 0)) + 200.0).abs() < 4.0, "{kind:?} bend down");
            assert!((cents(&|s| { PmsInstrument::set_bend_range(s, 12.0); PmsInstrument::pitch_bend(s, 8192 + 2048) }) - 300.0).abs() < 5.0);
            assert!((cents(&|s| PmsInstrument::note_bend(s, 57, -1.0)) + 100.0).abs() < 4.0, "{kind:?} note bend");
            assert!(cents(&|s| PmsInstrument::note_bend(s, 58, -1.0)).abs() < 3.0, "note bend leaked to another note");
            // Tuning set before the note: A4 and a per-pitch-class offset (A = class 9).
            let tuned = |f: &dyn Fn(&mut PluckedSynth)| {
                let mut s = PluckedSynth::new(FS, kind, 1);
                f(&mut s);
                s.note_on(57, 80);
                let base = PluckedSynth::new(FS, kind, 1).pitch_hz(57.0, 57);
                let l = render(&mut s, 0.9).0;
                1200.0 * (peak_hz_wide(&l[19_200..], base) / base).log2()
            };
            assert!((tuned(&|s| PmsInstrument::set_tuning_hz(s, 452.9)) - 50.0).abs() < 3.0, "{kind:?} A4");
            let mut m = [0.0; 12];
            m[9] = -31.0;
            assert!((tuned(&|s| PmsInstrument::set_micro_tuning(s, m)) + 31.0).abs() < 3.0, "{kind:?} micro tuning");
        }
    }

    fn peak_hz_wide(x: &[f32], around: f64) -> f64 {
        // Coarse search over +-3.5 semitones, then refine.
        let best = (-14..=14).map(|k| around * 2f64.powf(k as f64 / 48.0)).map(|f| {
            let w = TWO_PI * f / FS;
            let (mut re, mut im) = (0.0, 0.0);
            for (i, v) in x.iter().take(9600).enumerate() {
                re += *v as f64 * (w * i as f64).cos();
                im += *v as f64 * (w * i as f64).sin();
            }
            (re * re + im * im, f)
        });
        let f = best.fold((0.0, around), |a, b| if b.0 > a.0 { b } else { a }).1;
        peak_hz(x, f)
    }

    #[test]
    fn hands_damp_ring_and_slur() {
        // A harp string rings on after note-off; a guitar string is stopped, unless held by the pedal.
        let tail = |kind, sustain: bool| {
            let mut s = PluckedSynth::new(FS, kind, 1);
            if sustain {
                s.control_change(64, 127);
            }
            s.note_on(55, 90);
            render(&mut s, 0.3);
            s.note_off(55);
            render(&mut s, 0.5);
            rms(&render(&mut s, 0.1).0)
        };
        assert!(tail(PluckedKind::ConcertHarp, false) > 30.0 * tail(PluckedKind::ClassicalGuitar, false));
        assert!(tail(PluckedKind::ClassicalGuitar, true) > 30.0 * tail(PluckedKind::ClassicalGuitar, false));
        // Mute shortens, an octave harmonic keeps the pitch and thins the tone.
        let mut s = PluckedSynth::new(FS, PluckedKind::ClassicalGuitar, 1);
        assert!(s.set_control("mute", 1.0));
        s.note_on(55, 90);
        render(&mut s, 0.3);
        let muted = rms(&render(&mut s, 0.1).0);
        let mut s = PluckedSynth::new(FS, PluckedKind::ClassicalGuitar, 1);
        s.note_on(55, 90);
        render(&mut s, 0.3);
        assert!(rms(&render(&mut s, 0.1).0) > 4.0 * muted);
        let mut s = PluckedSynth::new(FS, PluckedKind::ConcertHarp, 1);
        assert!(s.set_control("harmonic", 0.25));
        s.note_on(72, 90);
        let l = render(&mut s, 0.8).0;
        let f = s.pitch_hz(72.0, 72);
        assert!((1200.0 * (peak_hz(&l[9600..], f) / f).log2()).abs() < 5.0);
        // Slur: the second note takes over the sounding string without a new pluck.
        let mut s = PluckedSynth::new(FS, PluckedKind::ClassicalGuitar, 1);
        assert!(s.set_control("legato", 0.5));
        s.note_on(60, 100);
        render(&mut s, 0.25);
        s.note_on(62, 100);
        let (l, r) = render(&mut s, 0.5);
        assert_eq!(s.voices.iter().filter(|v| v.on).count(), 1);
        assert_eq!(clicks(&l, &r), 0);
        let f = s.pitch_hz(62.0, 62);
        assert!((1200.0 * (peak_hz_wide(&l[9600..], f) / f).log2()).abs() < 6.0);
    }

    #[test]
    fn tremolo_strums_and_live_controls_do_not_click() {
        for kind in KINDS {
            let mut s = PluckedSynth::new(FS, kind, 2);
            let (mut l, mut r) = (Vec::new(), Vec::new());
            let mut go = |s: &mut PluckedSynth, secs: f64| {
                let (a, b) = render(s, secs);
                l.extend(a);
                r.extend(b);
            };
            for i in 0..12 {
                s.note_on(64, 70 + 4 * i); // re-plucking a ringing string
                go(&mut s, 0.07);
            }
            for n in [40u8, 47, 52, 55, 59, 64] {
                s.note_on(n, 100);
                go(&mut s, 0.012);
            }
            let ids: Vec<&str> = s.controls().iter().map(|c| c.id).collect();
            for (k, id) in ids.iter().enumerate() {
                s.set_control(id, if k % 2 == 0 { 1.0 } else { 0.0 });
                go(&mut s, 0.02);
                s.set_control(id, 0.5);
                go(&mut s, 0.02);
            }
            PmsInstrument::pitch_bend(&mut s, 12000);
            go(&mut s, 0.1);
            s.panic();
            go(&mut s, 0.05);
            assert_eq!(clicks(&l, &r), 0, "{kind:?}");
        }
    }

    #[test]
    fn suite_layer_bends_tunes_and_routes_mpe() {
        use crate::suite::Suite;
        for id in ["concert_harp", "celtic_harp", "classical_guitar", "guitar_arpeggios"] {
            let cents = |f: &dyn Fn(&mut Suite), near: f64| {
                let mut s = Suite::new(id, FS, 1).unwrap();
                f(&mut s);
                s.note_on(60, 90);
                let (mut l, mut r) = (vec![0f32; 43_200], vec![0f32; 43_200]);
                s.render(&mut l, &mut r);
                1200.0 * (peak_hz_wide(&l[19_200..], 261.6256 * 2f64.powf(near / 1200.0)) / 261.6256).log2()
            };
            let base = cents(&|_| {}, 0.0);
            let up = cents(&|s| {
                for (cc, v) in [(101, 0), (100, 0), (6, 12)] {
                    s.cc(cc, v);
                }
                s.pitch_bend(8192 + 4096);
            }, 600.0);
            assert!((up - base - 600.0).abs() < 8.0, "{id}: +6 st bend gave {up}");
            let fine = cents(&|s| {
                for (cc, v) in [(101, 0), (100, 1), (6, 96)] {
                    s.cc(cc, v);
                }
            }, 50.0);
            assert!((fine - base - 50.0).abs() < 5.0, "{id}: +50 cent fine tune gave {fine}");
            let mpe = cents(&|s| {
                s.set_mpe(5);
                s.midi(&[0xE1, 0, 64 + 5]);
            }, 0.0);
            assert!((mpe - base).abs() < 5.0, "{id}: a member-channel bend moved a note on another channel");
        }
    }
}
