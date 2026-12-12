//! Electric and upright bass (`src/bass.rs`): a modal string model.
//!
//! Each string is a bank of its own transverse modes (complex one-pole resonators),
//! which keeps every physical quantity explicit and exact:
//!   - stiffness: f_n = n f0 sqrt(1 + B n^2), B growing as the stopped length shrinks;
//!   - loss: a per-mode decay rate (air + internal + bridge), plus the dampers that
//!     players add: palm mute at the bridge, the releasing left hand, a finger resting
//!     on a node (natural harmonics), the plucking finger landing on a ringing string;
//!   - excitation: a force applied at the plucking point over time. A finger pulls the
//!     string aside and lets it slip (pull ramp, then release), a pick does the same
//!     faster, a thumb strikes (force pulse). Mode n receives sin(n pi beta);
//!   - a one-sided contact (frets / fingerboard) for slap, pop, buzz and fretless mwah;
//!   - pickups: velocity under each pole piece, sin(n pi x_p), with a magnetic aperture.
//!     Pluck point and pickups sit at fixed distances from the bridge, so their modal
//!     positions scale with the fretted length;
//!   - a second (fingerboard-parallel) polarization of the low modes, slightly detuned;
//!   - electronics: coil resonance, tone, DI low cut, EQ, drive, cabinet; or, for the
//!     upright, the bridge force driving a set of body modes into a stereo mic pair.
//! Fingering follows the left-hand position (MODO's CC4): a note is played on the
//! string whose fret lies nearest the hand.

use crate::dsp::{Biquad, DcBlocker, OnePole, Rng, TWO_PI};
use crate::instrument::{ControlGroup, ControlSpec, PmsInstrument};
use crate::reverb::StageAmbience;
use crate::wear::{Wear, WearDomain};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BassKind {
    PBass,
    JBass,
    MusicMan,
    Fretless,
    Upright,
    ViolinBass,
    Imperial6,
}

impl BassKind {
    pub fn from_name(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "jbass" | "j-bass" | "jazz" | "jazz_bass" | "j_bass" => Self::JBass,
            "mm" | "musicman" | "stingray" => Self::MusicMan,
            "fretless" => Self::Fretless,
            "upright" | "standup" | "walking" | "double_bass" => Self::Upright,
            "violin" | "violinbass" | "violin_bass" | "hofner" | "hollow" | "hollowbody" => Self::ViolinBass,
            "imperial" | "imperial6" | "imperial_6" | "6str" | "6string" | "fodera" => Self::Imperial6,
            _ => Self::PBass,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::PBass => "pbass",
            Self::JBass => "jbass",
            Self::MusicMan => "musicman",
            Self::Fretless => "fretless",
            Self::Upright => "upright",
            Self::ViolinBass => "violinbass",
            Self::Imperial6 => "imperial6",
        }
    }

    pub fn default_string_type(self) -> StringType {
        match self {
            Self::PBass | Self::ViolinBass | Self::Fretless => StringType::Flatwound,
            Self::JBass | Self::MusicMan | Self::Imperial6 => StringType::Roundwound,
            Self::Upright => StringType::UprightSteel,
        }
    }

    pub fn default_cab(self) -> CabType {
        if self == Self::Upright { CabType::AcousticMic } else { CabType::CleanDi }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BassArticulation {
    Finger,
    Pick,
    Slap,
    Pop,
    PalmMute,
    Harmonic,
    GhostNote,
}

impl BassArticulation {
    pub fn from_name(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "pick" => Self::Pick,
            "slap" | "thumb" => Self::Slap,
            "pop" => Self::Pop,
            "mute" | "palm" | "palmmute" | "palm_mute" => Self::PalmMute,
            "harm" | "harmonic" | "harmonics" => Self::Harmonic,
            "ghost" | "dead" | "deadnote" => Self::GhostNote,
            _ => Self::Finger,
        }
    }
    const ALL: [Self; 7] = [Self::Finger, Self::Pick, Self::Slap, Self::Pop, Self::PalmMute, Self::Harmonic, Self::GhostNote];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StringType {
    Roundwound,
    Flatwound,
    UprightSteel,
    UprightGut,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CabType {
    CleanDi,
    Cab1x15,
    Cab4x10,
    AcousticMic,
}

/// Player- and setup-facing state. Everything here is reachable through `CONTROLS`.
#[derive(Clone, Copy, Debug)]
pub struct BassParams {
    pub kind: BassKind,
    pub string_type: StringType,
    pub articulation: BassArticulation,
    pub cab: CabType,
    /// Pluck point, 0 = bridge .. 1 = neck (MODO CC3).
    pub pluck_pos: f64,
    /// Left-hand position, 0 = nut .. 1 = 17th fret (MODO CC4).
    pub lh_pos: f64,
    /// 0.5 = model's own pickup mix, 0 = first pickup only, 1 = second only.
    pub pickup_blend: f64,
    pub pickup_pos: f64,
    pub pickup_height: f64,
    pub tone: f64,
    pub cable: f64,
    pub palm_mute: f64,
    /// String clearance over the frets, 0.5 = factory setup.
    pub fret_action: f64,
    pub tube_drive: f64,
    /// 0 = DI .. 1 = cabinet.
    pub cab_mix: f64,
    pub eq: [f64; 3],
    pub vibrato_rate: f64,
    pub vibrato_depth: f64,
    /// String bend, -1..1 (MODO CC5, +-4 semitones).
    pub bend: f64,
    pub slide_time: f64,
    /// 0 = normal, otherwise a finger rests on node 1/(n+1): 1 = octave .. 4.
    pub harmonic_node: u8,
    pub let_ring: bool,
    /// Pitch wheel slides the left hand along the neck (MODO) instead of bending the string.
    pub wheel_slide: bool,
    pub legato_slide: bool,
    pub hopo: bool,
    pub hardness: f64,
    pub width: f64,
    pub scatter: f64,
    pub pluck_angle: f64,
    pub gauge: f64,
    pub age: f64,
    pub sustain: f64,
    pub release: f64,
    /// Upright body: size, damping, mic spread.
    pub body: [f64; 3],
    pub tuning_hz: f64,
    pub ambience: f64,
    pub volume: f64,
}

impl BassParams {
    pub fn for_kind(kind: BassKind) -> Self {
        Self {
            kind,
            string_type: kind.default_string_type(),
            articulation: BassArticulation::Finger,
            cab: kind.default_cab(),
            pluck_pos: 64.0 / 127.0,
            lh_pos: LH_DEFAULT,
            pickup_blend: 0.5,
            pickup_pos: 0.5,
            pickup_height: 0.5,
            tone: 1.0,
            cable: 0.5,
            palm_mute: 0.0,
            fret_action: 0.5,
            tube_drive: 0.0,
            cab_mix: 0.0,
            eq: [0.5; 3],
            vibrato_rate: 0.5,
            vibrato_depth: 0.0,
            bend: 0.0,
            slide_time: 0.3,
            harmonic_node: 0,
            let_ring: false,
            wheel_slide: false,
            legato_slide: false,
            hopo: false,
            hardness: 0.5,
            width: 0.5,
            scatter: 0.5,
            pluck_angle: 0.0,
            gauge: 0.5,
            age: 0.0,
            sustain: 0.5,
            release: 0.5,
            body: [0.5; 3],
            tuning_hz: 440.0,
            ambience: 0.0,
            volume: 100.0 / 127.0,
        }
    }
}

/// CC4 spans frets 0..17; the default hand sits at the 5th fret.
const LH_FRETS: f64 = 17.0;
const LH_DEFAULT: f64 = 5.0 / LH_FRETS;
const NM: usize = 128; // modes per string
const NH: usize = 24; // of which this many also carry the second polarization
const NC: usize = 48; // modes summed for the contact displacement
const F_TOP: f64 = 9000.0;
const CTL: usize = 32; // samples per control tick
const MAX_FRET: i32 = 24;
const HIT_LEN: usize = 8; // samples a fret impact lasts

/// One way of setting the string in motion.
#[derive(Clone, Copy)]
struct Exc {
    /// Time the finger takes to pull the string aside before it slips (s).
    pull: f64,
    /// Slip / strike duration (s).
    rel: f64,
    /// Contact width of finger / pick / thumb (fraction of scale, Gaussian).
    w: f64,
    gain: f64,
    /// Fixed pluck point (fraction of the open string from the bridge); 0 = the hand's.
    beta: f64,
    /// Force pulse (thumb, hammer) rather than pull-and-release.
    strike: bool,
    /// Strength of the string's impact on the last frets (0 = it never reaches them),
    /// and how many periods after the stroke it lands.
    throw: f64,
    hold: f64,
    /// The thumb / finger stays on the string after the stroke: for how many periods, and how
    /// hard it damps there (dB/s on modes with an antinode under it). It lets the first pulse
    /// out and swallows the returning wave.
    stay: f64,
    grip: f64,
}

#[derive(Clone, Copy)]
struct Model {
    n_str: usize,
    open: [u8; 6],
    /// Inharmonicity B of each open string.
    b: [f64; 6],
    /// Decay in dB/s: l0 + l1 f + l2 f^2 (f in kHz), per string: open, and stopped by a finger.
    loss: [[f64; 3]; 6],
    loss_stop: [[f64; 3]; 6],
    /// Neck / body resonances that drain the string: (Hz, half width Hz, extra dB/s).
    dead: [[f64; 3]; 4],
    /// A stopped note lands this many cents sharp (pressing stretches the string).
    stop_sharp: f64,
    /// Pickups: (distance from bridge / scale, gain).
    pu: [[f64; 2]; 2],
    /// Split coil: the treble-side half sits this much further from (+) or nearer (-) the bridge.
    pu_dx: f64,
    /// Magnetic aperture (fraction of scale).
    ap: f64,
    /// DI low cut: (corner Hz, floor dB, order).
    shelf: [f64; 3],
    /// Coil resonance (Hz, Q).
    coil: [f64; 2],
    /// Pluck point (fraction of the open string) = p0 + p1 v + p2 v^2, v = CC3 / 127.
    pluck: [f64; 3],
    fing: Exc,
    pick: Exc,
    slap: Exc,
    pop: Exc,
    vel_exp: f64,
    gain: f64,
    /// Level trim per string, dB.
    trim: [f64; 6],
    /// Palm mute at full: dB/s constant, per kHz, per kHz^2.
    mute: [f64; 3],
    /// Left hand lifting off: dB/s constant, per kHz.
    rel: [f64; 2],
    fretless: bool,
    upright: bool,
    /// Pitch rise at full amplitude, cents (the stretched string is tighter on average).
    tension: f64,
    /// Upright body modes: (Hz, Q, gain to the left mic, right / left).
    body: [[f64; 4]; 8],
}

/// Starting point for the upright body: A0 air mode, T1 top mode, then plate modes.
const UPRIGHT_MODES: [[f64; 4]; 8] = [
    [77.9, 7.85, 3.95, 0.95],
    [109.8, 12.0, 1.10, 1.11],
    [216.0, 7.85, 1.40, 0.89],
    [290.0, 2.0, 0.65, 1.14],
    [430.0, 6.0, 0.24, 0.83],
    [580.0, 5.5, 0.14, 1.21],
    [760.0, 5.0, 0.08, 0.81],
    [1080.0, 4.5, 0.04, 1.25],
];

const E4: [u8; 6] = [28, 33, 38, 43, 48, 53];
const B6: [u8; 6] = [23, 28, 33, 38, 43, 48];

impl Model {
    fn for_kind(kind: BassKind) -> Self {
        let ex = |pull: f64, rel: f64, w: f64, gain: f64, beta: f64, strike: bool, throw: f64| Exc { pull, rel, w, gain, beta, strike, throw, hold: if strike { 0.5 } else { 1.0 }, stay: 0.0, grip: 0.0 };
        // (pickups, finger slip s, finger pull s, finger width, DI low cut, B per string, open loss, stopped loss)
        #[allow(clippy::type_complexity)]
        let (pu, t_rel, t_pull, w, shelf, b, lo, ls): ([[f64; 2]; 2], f64, f64, f64, [f64; 3], [f64; 6], [[f64; 3]; 6], [[f64; 3]; 6]) = match kind {
            BassKind::PBass => (
                [[0.1496, 1.0], [0.2111, 0.903]], 0.0005, 0.0070, 0.0076, [52.5, -21.7, 8.0],
                [1.44e-4, 1.45e-4, 1.12e-4, 1.9e-4, 0.0, 0.0],
                [[0.3, 14.0, 6.6], [0.4, 12.0, 6.0], [0.6, 9.0, 5.0], [0.9, 10.0, 4.0], [0.0; 3], [0.0; 3]],
                [[1.1, 7.4, 31.9], [1.3, 6.2, 26.3], [2.5, 3.3, 19.9], [2.9, 10.7, 10.5], [0.0; 3], [0.0; 3]],
            ),
            BassKind::JBass => (
                [[0.1198, 1.0], [0.0806, -0.357]], 0.0023, 0.0044, 0.0076, [61.4, -20.7, 7.0],
                [1.33e-4, 1.39e-4, 1.13e-4, 1.9e-4, 0.0, 0.0],
                [[2.1, 10.9, 5.1], [2.0, 9.0, 4.5], [1.5, 9.0, 4.0], [2.0, 9.0, 3.5], [0.0; 3], [0.0; 3]],
                [[4.0, 10.0, 22.0], [4.0, 14.0, 10.4], [2.0, 20.0, 3.0], [3.1, 18.0, 4.0], [0.0; 3], [0.0; 3]],
            ),
            BassKind::ViolinBass => (
                [[0.253, 1.0], [0.1659, 0.262]], 0.0004, 0.0057, 0.0218, [61.5, -3.9, 7.0],
                [2.35e-4, 2.40e-4, 2.0e-4, 2.4e-4, 0.0, 0.0],
                [[0.5, 90.0, 4.0], [0.8, 60.0, 10.0], [1.0, 70.0, 10.0], [2.0, 60.0, 20.0], [0.0; 3], [0.0; 3]],
                [[0.5, 130.0, 100.0], [1.0, 55.0, 31.0], [1.0, 110.0, 10.0], [5.0, 40.0, 100.0], [0.0; 3], [0.0; 3]],
            ),
            BassKind::Imperial6 => (
                [[0.1343, 1.0], [0.1508, -0.52]], 0.0028, 0.0057, 0.0063, [80.0, -4.5, 7.0],
                [1.70e-4, 1.57e-4, 1.38e-4, 1.11e-4, 1.05e-4, 1.08e-4],
                [[0.2, 2.8, 9.0], [0.4, 2.0, 7.0], [0.3, 3.0, 5.0], [0.5, 2.5, 4.0], [1.5, 1.0, 4.0], [2.0, 1.0, 3.0]],
                [[0.5, 9.2, 39.3], [1.1, 2.0, 23.7], [0.4, 5.9, 14.8], [1.0, 3.9, 11.7], [3.8, 0.5, 10.9], [3.3, 1.3, 5.5]],
            ),
            BassKind::Upright => (
                [[0.1097, 1.0], [0.20, 0.0]], 0.0021, 0.0058, 0.0030, [62.0, -30.0, 4.0],
                [1.5e-5, 1.5e-5, 1.2e-5, 1.0e-5, 0.0, 0.0],
                [[4.0, 2.4, 104.0], [4.0, 2.0, 60.0], [5.0, 2.0, 50.0], [6.0, 2.0, 40.0], [0.0; 3], [0.0; 3]],
                [[2.4, 0.0, 40.0], [5.6, 0.0, 23.0], [8.0, 0.0, 40.0], [10.0, 0.0, 15.0], [0.0; 3], [0.0; 3]],
            ),
            _ => (
                [[0.1097, 1.0], [0.20, 0.0]], 0.0021, 0.0058, 0.0030, [72.2, -14.5, 8.0],
                [1.40e-4, 1.37e-4, 1.05e-4, 1.9e-4, 0.0, 0.0],
                [[0.3, 17.0, 7.6], [0.5, 10.0, 8.0], [0.8, 8.0, 9.0], [1.0, 10.0, 6.0], [0.0; 3], [0.0; 3]],
                [[1.0, 17.9, 23.1], [1.5, 10.8, 23.6], [2.0, 6.0, 25.0], [2.0, 14.0, 12.0], [0.0; 3], [0.0; 3]],
            ),
        };
        let six = kind == BassKind::Imperial6;
        let up = kind == BassKind::Upright;
        let mut m = Self {
            n_str: if six { 6 } else { 4 },
            open: if six { B6 } else { E4 },
            b,
            loss: lo,
            loss_stop: ls,
            dead: [[0.0; 3]; 4],
            stop_sharp: if kind == BassKind::Fretless { 3.0 } else { 0.0 },
            pu,
            pu_dx: 0.0,
            ap: 0.002,
            shelf,
            coil: [5200.0, 0.9],
            pluck: [0.1367, 0.1506, 0.0764],
            fing: ex(t_pull, t_rel, w, 1.0, 0.0, false, 0.0),
            pick: ex(0.0028, 0.0008, 0.5 * w, 0.8, 0.0, false, 0.0),
            slap: ex(0.0, 0.0012, 0.001, -1.0, 0.36, true, 0.0),
            pop: ex(0.008, 0.0004, 0.001, 1.3, 0.30, false, 0.0),
            vel_exp: 0.81,
            gain: 0.25,
            trim: [0.0; 6],
            mute: [8.0, 60.0, 120.0],
            rel: [500.0, 600.0],
            fretless: up || kind == BassKind::Fretless,
            upright: up,
            tension: if up { 4.5 } else { 0.0 },
            body: UPRIGHT_MODES,
        };
        for (k, v) in fitted(kind) {
            m.tune(k, *v);
        }
        m
    }

    fn tune(&mut self, key: &str, v: f64) {
        let (k, i) = match key.split_once('.') {
            Some((k, i)) => (k, i.parse::<usize>().unwrap_or(0)),
            None => (key, 0),
        };
        let exc = |e: &mut Exc, f: &str| match f {
            "pull" => e.pull = v,
            "rel" => e.rel = v,
            "w" => e.w = v,
            "gain" => e.gain = v,
            "beta" => e.beta = v,
            "throw" => e.throw = v,
            "hold" => e.hold = v,
            "stay" => e.stay = v,
            "grip" => e.grip = v,
            _ => eprintln!("bass tune: unknown {key}"),
        };
        match k {
            "b" => self.b[i] = v,
            "l0" => self.loss[i][0] = v,
            "l1" => self.loss[i][1] = v,
            "l2" => self.loss[i][2] = v,
            "dead" => self.dead[i / 3][i % 3] = v,
            "ls0" => self.loss_stop[i][0] = v,
            "ls1" => self.loss_stop[i][1] = v,
            "ls2" => self.loss_stop[i][2] = v,
            "sharp" => self.stop_sharp = v,
            "pux" => self.pu[i][0] = v,
            "pug" => self.pu[i][1] = v,
            "pudx" => self.pu_dx = v,
            "ap" => self.ap = v,
            "shelf" => self.shelf[i] = v,
            "coil" => self.coil[i] = v,
            "pluck" => self.pluck[i] = v,
            "vel" => self.vel_exp = v,
            "gain" => self.gain = v,
            "trim" => self.trim[i] = v,
            "mute" => self.mute[i] = v,
            "rel" => self.rel[i] = v,
            "tension" => self.tension = v,
            "bf" => self.body[i][0] = v,
            "bq" => self.body[i][1] = v,
            "bl" => self.body[i][2] = v,
            "br" => self.body[i][3] = v,
            _ => match k.split_once('_') {
                Some(("fing", f)) => exc(&mut self.fing, f),
                Some(("pick", f)) => exc(&mut self.pick, f),
                Some(("slap", f)) => exc(&mut self.slap, f),
                Some(("pop", f)) => exc(&mut self.pop, f),
                _ => eprintln!("bass tune: unknown {key}"),
            },
        }
    }
}

/// Values fitted against the reference captures (engine in the loop), applied over the
/// physical starting point in `Model::for_kind`.
fn fitted(kind: BassKind) -> &'static [(&'static str, f64)] {
    match kind {
        BassKind::PBass => &[("pick_pull", 0.0040003), ("pick_rel", 0.00042183), ("pick_w", 0.00024496), ("pick_gain", 0.85338), ("pick_beta", 0.23799), ("mute.0", 8.326), ("mute.1", 134.67), ("mute.2", 647.34), ("l0.0", 0.18415), ("l1.0", 13.331), ("l2.0", 10.128), ("ls0.0", 1.7506), ("ls1.0", 17.028), ("ls2.0", 30.578), ("shelf.0", 58.248), ("shelf.1", -10.214), ("fing_pull", 0.01107), ("pluck.0", 0.13949), ("pudx", -0.026377), ("pux.0", 0.18029), ("pux.1", 0.18919), ("pug.1", 0.23322), ("fing_w", 0.0081263), ("fing_rel", 0.0014533), ("trim.1", -2.9709), ("trim.2", -3.7352), ("trim.3", -0.8314), ("slap_rel", 0.0046226), ("slap_w", 0.017328), ("slap_gain", -6.0469), ("slap_beta", 0.35611), ("slap_throw", 0.0083023), ("slap_hold", 0.76692), ("pop_pull", 0.0060066), ("pop_rel", 0.0013821), ("pop_w", 0.0050398), ("pop_gain", 1.4056), ("pop_beta", 0.33044), ("pop_throw", 0.018184), ("pop_hold", 0.99064), ("slap_stay", 0.86383), ("slap_grip", 1312.4), ("pop_stay", 1.1912), ("pop_grip", 1416.1)],
        BassKind::JBass => &[("pick_pull", 0.0036266), ("pick_rel", 0.0015557), ("pick_w", 0.0013687), ("pick_gain", 0.84907), ("pick_beta", 0.25991), ("mute.0", 0.0), ("mute.1", 302.25), ("mute.2", 11.922), ("rel.0", 2994.0), ("rel.1", 3245.7), ("l0.0", 1.8713), ("l1.0", 4.6706), ("l2.0", 16.881), ("dead.0", 299.79), ("dead.1", 14.584), ("dead.2", 4.4983), ("shelf.0", 61.34), ("pux.0", 0.066102), ("pux.1", 0.18502), ("pug.1", 0.79147), ("shelf.1", -10.834), ("fing_w", 0.0081992), ("fing_rel", 0.0028816), ("fing_pull", 0.0079226), ("pluck.0", 0.13518), ("trim.1", -2.1568), ("trim.2", 0.53835), ("trim.3", -0.23671), ("slap_rel", 0.0053858), ("slap_w", 0.0097909), ("slap_gain", -7.1325), ("slap_beta", 0.36013), ("slap_throw", 0.005498), ("slap_hold", 0.80003), ("pop_pull", 0.0074101), ("pop_rel", 0.002151), ("pop_w", 0.0036194), ("pop_gain", 1.7685), ("pop_beta", 0.31737), ("pop_throw", 0.020268), ("pop_hold", 0.92847), ("slap_stay", 0.88974), ("slap_grip", 1357.2), ("pop_stay", 1.2861), ("pop_grip", 1377.4)],
        BassKind::ViolinBass => &[("shelf.1", -4.9894), ("shelf.0", 63.787), ("fing_pull", 0.0062741), ("fing_rel", 0.00030222), ("fing_w", 0.027174), ("pux.0", 0.25585), ("pux.1", 0.17011), ("pug.1", 0.29512), ("pluck.0", 0.13344), ("trim.1", -2.2414), ("trim.2", 1.4654), ("trim.3", -7.9879), ("pick_pull", 0.0051253), ("pick_rel", 0.00033843), ("pick_w", 0.00069168), ("pick_gain", 0.70364), ("pick_beta", 0.24392), ("rel.0", 1702.6), ("rel.1", 951.95), ("l0.0", 0.032586), ("l1.0", 33.387), ("l2.0", 95.566), ("ls0.0", 1.7404), ("ls1.0", 67.356), ("ls2.0", 126.52), ("slap_rel", 0.0022352), ("slap_w", 0.003338), ("slap_gain", -1.0587), ("slap_beta", 0.38531), ("slap_throw", 0.051008), ("slap_hold", 0.59519), ("pop_pull", 0.007344), ("pop_rel", 0.0005), ("pop_w", 0.0064444), ("pop_gain", 0.63105), ("pop_beta", 0.35315), ("pop_throw", 0.096798), ("pop_hold", 0.8352), ("slap_stay", 0.83869), ("slap_grip", 1367.6), ("pop_stay", 0.94647), ("pop_grip", 1048.4)],
        BassKind::Imperial6 => &[("pick_pull", 0.0049823), ("pick_rel", 0.0018329), ("pick_w", 0.0020915), ("pick_gain", 0.7816), ("pick_beta", 0.23088), ("mute.0", 16.451), ("mute.1", 197.33), ("mute.2", 302.65), ("l0.0", 0.58797), ("l1.0", 0.84274), ("l2.0", 6.7454), ("ls0.0", 1.1159), ("ls1.0", 8.1209), ("ls2.0", 38.568), ("trim.1", -0.12038), ("trim.2", 0.65115), ("trim.3", 0.88982), ("pux.0", 0.069854), ("pux.1", 0.175), ("pug.1", 1.3607), ("shelf.1", -9.1018), ("shelf.0", 83.441), ("fing_w", 0.0028462), ("fing_rel", 0.0037233), ("fing_pull", 0.006582), ("pluck.0", 0.13208), ("trim.4", -0.15786), ("trim.5", 2.0885), ("slap_rel", 0.0042803), ("slap_w", 0.029903), ("slap_gain", -3.2111), ("slap_beta", 0.23099), ("slap_throw", 0.012799), ("slap_hold", 0.6792), ("pop_pull", 0.010094), ("pop_rel", 0.00090176), ("pop_w", 0.0027423), ("pop_gain", 0.66078), ("pop_beta", 0.35191), ("pop_throw", 0.045888), ("pop_hold", 0.84236), ("slap_stay", 0.99069), ("slap_grip", 974.87), ("pop_stay", 0.98501), ("pop_grip", 1393.0)],
        BassKind::Fretless => &[("shelf.1", -14.153), ("shelf.0", 71.764), ("fing_pull", 0.0052614), ("fing_rel", 0.0021673), ("fing_w", 0.0050687), ("pux.0", 0.11295), ("pluck.0", 0.13098), ("trim.1", 0.53015), ("trim.2", 0.39099), ("trim.3", -0.39857), ("pick_pull", 0.0045834), ("pick_rel", 0.00049605), ("pick_w", 0.0004363), ("pick_gain", 0.96195), ("pick_beta", 0.23295), ("mute.0", 2.7675), ("mute.1", 360.73), ("mute.2", 57.217), ("rel.0", 2974.3), ("rel.1", 2581.3), ("l0.0", 0.039998), ("l1.0", 11.11), ("l2.0", 14.799), ("ls0.0", 0.65576), ("ls1.0", 8.4194), ("ls2.0", 47.441), ("slap_rel", 0.0054914), ("slap_w", 0.00029459), ("slap_gain", -6.3199), ("slap_beta", 0.36), ("slap_throw", 0.011126), ("slap_hold", 0.68212), ("pop_pull", 0.0094422), ("pop_rel", 0.00053878), ("pop_w", 0.0002), ("pop_gain", 2.3743), ("pop_beta", 0.32736), ("pop_throw", 0.095422), ("pop_hold", 1.1073), ("slap_stay", 0.99408), ("slap_grip", 998.13), ("pop_stay", 1.5472), ("pop_grip", 1846.2)],
        BassKind::Upright => &[("fing_pull", 0.0073537), ("bl.4", 0.17094), ("bl.5", 0.32856), ("bl.6", 0.14186), ("bl.7", 0.22402), ("bf.0", 79.118), ("bf.1", 107.84), ("bf.2", 215.4), ("bf.3", 296.45), ("bq.0", 11.821), ("bq.1", 8.6179), ("bq.2", 6.6467), ("bq.3", 1.5495), ("bl.0", 3.8824), ("bl.1", 0.99832), ("bl.2", 1.1853), ("bl.3", 1.3095), ("shelf.0", 67.852), ("shelf.1", -27.221), ("shelf.2", 3.243), ("pluck.0", 0.13534), ("pluck.1", 0.15108), ("pluck.2", 0.082901), ("fing_w", 0.00094977), ("fing_rel", 0.0019157), ("trim.1", -1.1178), ("trim.2", -1.2325), ("trim.3", -6.59)],
        _ => &[],
    }
}

/// What the hands and the setup are doing right now, shared by all strings.
#[derive(Clone, Copy)]
struct Ctx {
    fs: f64,
    a4: f64,
    micro: [f64; 12],
    bend_st: f64,
    slide_st: f64,
    vib_depth: f64,
    vib_rate: f64,
    mute: f64,
    /// Fret clearance in displacement units; contact is evaluated only when `buzz`.
    clear: f64,
    buzz: bool,
    pu_g: [f64; 2],
    pu_shift: f64,
    ap: f64,
    loss_hf: f64,
    loss_lf: f64,
    b_scale: f64,
    rel_scale: f64,
    slide_rate: f64,
    let_ring: bool,
    /// Wear: per-string detune (cents), intonation error (cents per fret), false-beat depth.
    w_detune: [f64; 6],
    w_inton: f64,
    w_false: f64,
    w_dead: f64,
    w_fretbuzz: f64,
    w_seed: u64,
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    acc.iter().sum::<f32>() + ra.iter().zip(rb).map(|(x, y)| x * y).sum::<f32>()
}

fn hash01(seed: u64, a: u32, b: u32) -> f64 {
    let mut z = seed ^ ((a as u64) << 32 | b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// One string.
pub struct BassVoice {
    idx: usize,
    open_midi: u8,
    n: usize,
    re: [f32; NM],
    im: [f32; NM],
    cr: [f32; NM],
    ci: [f32; NM],
    gin: [f32; NM],
    gout: [f32; NM],
    gcon: [f32; NM],
    dcon: [f32; NC],
    // second polarization of the low modes
    hre: [f32; NH],
    him: [f32; NH],
    hcr: [f32; NH],
    hci: [f32; NH],
    pol: f32,
    // exciter
    stage: u8,
    exc_t: f32,
    exc_pull: f32,
    exc_rel: f32,
    exc_f: f32,
    strike: bool,
    beta_e: f64,
    // contact
    con_on: bool,
    con_h: f32,
    con_k: f32,
    con_c: f32,
    con_h0: f64,
    stay: f64,
    grip: f64,
    grip_cur: f64,
    hit_wait: i32,
    hit_t: f32,
    hit_f: f32,
    pen_prev: f32,
    throw: f64,
    // hands
    active: bool,
    key: Option<u8>,
    held: bool,
    fret_cur: f64,
    fret_target: f64,
    vib_phase: f64,
    rel: f64,
    mute_s: f64,
    touch: f64,
    touch_hold: i32,
    node: u8,
    ghost: bool,
    choke: f64,
    dirty: bool,
    last_pitch: f64,
    w1: f64,
    peak: f32,
    quiet: u32,
    bridge: bool,
    slide_speed: f64,
    last_pos: f64,
    tens: f64,
    bend: f64,
    age: u64,
}

impl BassVoice {
    pub fn new(_fs_out: f64, string_idx: usize, open_midi: u8, seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ 0xBA55);
        Self {
            idx: string_idx,
            open_midi,
            n: 0,
            re: [0.0; NM],
            im: [0.0; NM],
            cr: [0.0; NM],
            ci: [0.0; NM],
            gin: [0.0; NM],
            gout: [0.0; NM],
            gcon: [0.0; NM],
            dcon: [0.0; NC],
            hre: [0.0; NH],
            him: [0.0; NH],
            hcr: [0.0; NH],
            hci: [0.0; NH],
            pol: 0.0,
            stage: 0,
            exc_t: 0.0,
            exc_pull: 1.0,
            exc_rel: 1.0,
            exc_f: 0.0,
            strike: false,
            beta_e: 0.2,
            con_on: false,
            con_h: 1.0,
            con_k: 0.0,
            con_c: 0.0,
            con_h0: 1.0,
            stay: 0.0,
            grip: 0.0,
            grip_cur: 0.0,
            hit_wait: -1,
            hit_t: 0.0,
            hit_f: 0.0,
            pen_prev: 0.0,
            throw: 0.0,
            active: false,
            key: None,
            held: false,
            fret_cur: 0.0,
            fret_target: 0.0,
            vib_phase: rng.next_unipolar() * TWO_PI,
            rel: 0.0,
            mute_s: 0.0,
            touch: 0.0,
            touch_hold: 0,
            node: 0,
            ghost: false,
            choke: 0.0,
            dirty: true,
            last_pitch: -1.0,
            w1: 0.01,
            peak: 0.0,
            quiet: 0,
            bridge: false,
            slide_speed: 0.0,
            last_pos: 0.0,
            tens: 0.0,
            bend: 0.0,
            age: 0,
        }
    }

    pub fn is_active(&self) -> bool {
        self.active
    }
    pub fn is_held(&self) -> bool {
        self.held
    }
    pub fn active_note(&self) -> Option<u8> {
        self.key
    }
    pub fn open_midi(&self) -> u8 {
        self.open_midi
    }

    fn silence(&mut self) {
        self.re = [0.0; NM];
        self.im = [0.0; NM];
        self.hre = [0.0; NH];
        self.him = [0.0; NH];
        self.stage = 0;
        self.active = false;
        self.key = None;
        self.held = false;
        self.peak = 0.0;
        self.quiet = 0;
    }

    /// Where the string is stopped. The wheel in slide mode moves the hand along the neck.
    fn sounding_fret(&self, m: &Model, cx: &Ctx) -> f64 {
        let p = (self.fret_cur + cx.slide_st).max(0.0);
        if m.fretless {
            p
        } else if (self.fret_cur - self.fret_target).abs() > 1e-9 {
            // a stopped string sounds from the last fret the finger has passed
            if self.fret_target > self.fret_cur { p.floor() } else { p.ceil() }
        } else {
            p.round()
        }
    }

    /// Start a stroke. `fret` may be fractional (fretless intonation is the player's).
    #[allow(clippy::too_many_arguments)]
    fn pluck(&mut self, m: &Model, cx: &Ctx, key: u8, fret: f64, vel: f64, e: &Exc, beta: f64, hard: f64, width: (f64, f64), node: u8, ghost: bool, pol: f64) {
        if !self.active {
            self.silence();
        }
        self.active = true;
        self.key = Some(key);
        self.held = true;
        self.fret_cur = fret;
        self.fret_target = fret;
        self.last_pos = cx.slide_st;
        self.slide_speed = 0.0;
        self.node = node;
        self.ghost = ghost;
        self.touch = if node > 0 { 1.0 } else { 0.0 };
        self.touch_hold = (0.045 * cx.fs / CTL as f64) as i32;
        self.rel = 0.0;
        self.quiet = 0;
        self.age = 0;
        self.bend = 0.0;
        self.throw = e.throw;
        self.hit_wait = -1;
        self.grip = e.grip;
        self.grip_cur = if e.strike { e.grip } else { 0.0 };
        self.stay = -e.stay; // periods; turned into seconds once the pitch is known
        self.strike = e.strike;
        self.exc_pull = (e.pull * cx.fs).max(1.0) as f32;
        self.exc_rel = (e.rel * hard * cx.fs).max(2.0) as f32;
        self.exc_t = 0.0;
        self.stage = if e.strike || e.pull <= 0.0 { 2 } else { 1 };
        self.choke = if self.stage == 1 { 1.0 } else { 0.0 };
        self.pol = pol as f32;
        self.dirty = true;
        self.update(m, cx);
        let rho = 0.5f64.powf(fret / 12.0);
        let b = if e.beta > 0.0 { e.beta } else { beta };
        self.beta_e = (b / rho).min(0.5 + 0.45 * (b / rho - 0.5).tanh().max(0.0)).clamp(0.02, 0.95);
        for i in 0..NM {
            let n = (i + 1) as f64;
            let w = (-0.5 * (std::f64::consts::PI * n * (e.w * width.0 + width.1) / rho).powi(2)).exp();
            self.gin[i] = ((n * std::f64::consts::PI * self.beta_e).sin() * w) as f32;
        }
        let amp = m.gain * vel.powf(m.vel_exp) * e.gain * 10f64.powf(m.trim[self.idx] / 20.0);
        self.tens = m.tension * vel.powf(2.0 * m.vel_exp);
        // a strike delivers its momentum in one short pulse; a pluck holds the force until the slip
        self.exc_f = (amp * self.w1 * if e.strike { 0.5 / (self.w1 * self.exc_rel as f64) } else { 1.0 }) as f32;
        // a thumb is thrown off by the returning wave (periods); a popping finger takes its own
        // time to clear the string (units of 10 ms)
        self.stay = if e.strike { -self.stay * TWO_PI / self.w1 / cx.fs } else { -self.stay * 0.01 };
        if e.throw > 0.0 {
            // slap and pop: the string is driven onto the last frets. The wave needs a fraction of
            // a period to get there; the impact is a hard, point-like blow at the fret
            let period = TWO_PI / self.w1;
            self.hit_wait = (self.exc_pull as f64 * if e.strike { 0.0 } else { 1.0 } + e.hold * period) as i32;
            self.hit_t = 0.0;
            self.hit_f = (amp.abs() * e.throw * vel * 0.5 / HIT_LEN as f64) as f32;
        }
        self.dirty = true;
    }

    /// Hammer-on / pull-off (instant) or slide (glides at the hand's speed) to a new fret.
    fn legato(&mut self, key: u8, fret: f64, slide: bool, vel: f64, m: &Model) {
        self.key = Some(key);
        self.held = true;
        self.rel = 0.0;
        self.fret_target = fret;
        if !slide {
            let up = fret > self.fret_cur;
            // a finger landing on an open string swallows part of the motion; between stopped
            // notes the string is already terminated by flesh and little is lost
            let keep = if up && self.fret_cur < 0.01 { 0.42 } else if up { 0.95 } else { 0.86 };
            for i in 0..self.n {
                self.re[i] *= keep;
                self.im[i] *= keep;
            }
            self.fret_cur = fret;
            // the hammering finger strikes right at the new termination; a pull-off plucks there
            self.strike = true;
            self.exc_rel = 40.0;
            self.exc_t = 0.0;
            self.stage = 2;
            let k = m.gain * vel * if up { 0.10 } else { 0.16 };
            self.exc_f = (k * 0.5 / self.exc_rel as f64) as f32;
            for i in 0..NM {
                let n = (i + 1) as f64;
                self.gin[i] = ((n * std::f64::consts::PI * 0.955).sin() / (1.0 + (n / 30.0).powi(4)).sqrt()) as f32;
            }
        }
        self.dirty = true;
    }

    fn release(&mut self) {
        self.held = false;
    }

    /// Control-rate update of hands, pitch and (when anything moved) the mode tables.
    fn tick(&mut self, m: &Model, cx: &Ctx) {
        let dt = CTL as f64 / cx.fs;
        let step = |x: &mut f64, target: f64, tau: f64, dirty: &mut bool| {
            if (*x - target).abs() > 1e-6 {
                let d = dt / tau;
                *x = if (*x - target).abs() <= d { target } else { *x + d * (target - *x).signum() };
                *dirty = true;
            }
        };
        let mut dirty = self.dirty;
        let rel_t = if self.held || cx.let_ring { 0.0 } else { 1.0 };
        step(&mut self.rel, rel_t, 0.012, &mut dirty);
        step(&mut self.mute_s, cx.mute, 0.02, &mut dirty);
        if self.grip > 0.0 {
            if self.stage != 1 && self.stay > 0.0 {
                self.stay -= dt;
            }
            let g = if self.stay > 0.0 { self.grip } else { 0.0 };
            step(&mut self.grip_cur, g, 0.0015 / self.grip.max(1.0), &mut dirty);
            if g == 0.0 && self.grip_cur == 0.0 {
                self.grip = 0.0;
            }
        }
        let choke_t = if self.stage == 1 { 1.0 } else { 0.0 };
        step(&mut self.choke, choke_t, 0.001, &mut dirty);
        if self.touch > 0.0 && self.stage == 0 {
            self.touch_hold -= 1;
            if self.touch_hold < 0 {
                step(&mut self.touch, 0.0, 0.01, &mut dirty);
            }
        }
        if (self.fret_cur - self.fret_target).abs() > 1e-9 {
            let d = cx.slide_rate * dt;
            let gap = self.fret_target - self.fret_cur;
            self.fret_cur = if gap.abs() <= d { self.fret_target } else { self.fret_cur + d * gap.signum() };
            dirty = true;
        }
        if self.tens > 0.0 {
            self.tens *= (-dt / 1.5).exp();
            if self.tens < 0.02 {
                self.tens = 0.0;
            }
        }
        self.vib_phase += TWO_PI * cx.vib_rate * dt;
        if self.vib_phase > TWO_PI {
            self.vib_phase -= TWO_PI;
        }
        // a hand shifted along the neck (wheel slide) relaxes its grip and rubs energy out of the
        // string; a deliberate legato slide keeps the finger pressed and loses next to nothing
        let pos = cx.slide_st;
        self.slide_speed = ((pos - self.last_pos).abs() / dt).min(60.0);
        self.last_pos = pos;
        let pitch = self.pitch(m, cx);
        if (pitch - self.last_pitch).abs() > 1e-7 || self.slide_speed > 0.0 {
            dirty = true;
        }
        self.dirty = dirty;
        if dirty {
            self.update(m, cx);
        }
        if self.stage == 0 {
            if self.peak < 3e-7 {
                self.quiet += 1;
                if self.quiet > 8 {
                    self.silence();
                }
            } else {
                self.quiet = 0;
            }
        }
        self.peak = 0.0;
    }

    fn pitch(&self, m: &Model, cx: &Ctx) -> f64 {
        let fret = self.sounding_fret(m, cx);
        let vib = cx.vib_depth * self.vib_phase.sin();
        let key = self.open_midi as f64 + fret;
        let pc = (key.round() as i64).rem_euclid(12) as usize;
        key + cx.bend_st + self.bend + vib + self.tens / 100.0 + (cx.micro[pc] + cx.w_detune[self.idx] + cx.w_inton * fret + if fret > 0.01 { m.stop_sharp } else { 0.0 }) / 100.0
    }

    fn update(&mut self, m: &Model, cx: &Ctx) {
        use std::f64::consts::PI;
        self.dirty = false;
        let pitch = self.pitch(m, cx);
        self.last_pitch = pitch;
        let f0 = cx.a4 * ((pitch - 69.0) / 12.0).exp2();
        let fret = self.sounding_fret(m, cx);
        let rho = 0.5f64.powf(fret / 12.0);
        let b = m.b[self.idx] * cx.b_scale / (rho * rho);
        let l = if fret > 0.01 { m.loss_stop[self.idx] } else { m.loss[self.idx] };
        let w1 = TWO_PI * f0 / cx.fs;
        self.w1 = w1;
        let k_db = std::f64::consts::LN_10 / 20.0 / cx.fs;
        let dx = cx.pu_shift + if 2 * self.idx >= m.n_str { m.pu_dx } else { 0.0 };
        let (x1, x2) = ((m.pu[0][0] + dx) / rho, (m.pu[1][0] + dx) / rho);
        // past the 12th-fret region a pickup can lie beyond the string's midpoint: sin() handles it
        let (g1, g2) = (cx.pu_g[0], cx.pu_g[1]);
        let ap = cx.ap / rho;
        let lvl = 10f64.powf(m.shelf[1] / 20.0);
        // slap and pop land on the last frets; a low action buzzes on the fret next to the finger
        let xc = if self.throw > 0.0 { (0.33 / rho).min(0.9439) } else { 0.9439 };
        let node = (self.node as f64 + 1.0).max(2.0);
        // wear: a few frets are worn flat (the note dies early) or stand proud (it buzzes)
        let fr = fret.round() as u32;
        let fault = |salt: u32, rate: f64| if rate > 0.0 && fr > 0 { ((rate - hash01(cx.w_seed, self.idx as u32 * 64 + fr, salt)) / rate).max(0.0) } else { 0.0 };
        let dead_fret = fault(7, 0.15 * cx.w_dead);
        let proud = fault(9, 0.2 * cx.w_fretbuzz);
        let mut n_act = 0;
        let mut ksum = 0.0;
        let mut vsum = 0.0;
        for i in 0..NM {
            let n = (i + 1) as f64;
            let mut f = n * f0 * (1.0 + b * n * n).sqrt();
            if cx.w_false > 0.0 {
                // corroded windings: mass is uneven along the string, partials drift off the series
                f *= 1.0 + cx.w_false * 0.004 * (hash01(cx.w_seed, self.idx as u32, i as u32) - 0.5) * (n / 8.0).min(1.0);
            }
            if f > F_TOP {
                break;
            }
            n_act = i + 1;
            let fk = f * 1e-3;
            let mut s = (l[0] * cx.loss_lf + (l[1] * fk + l[2] * fk * fk) * cx.loss_hf).max(0.2);
            for d in &m.dead {
                if d[2] != 0.0 {
                    let u = (f - d[0]) / d[1];
                    s += d[2] / (1.0 + u * u);
                }
            }
            if self.mute_s > 0.0 {
                s += self.mute_s * (m.mute[0] + m.mute[1] * fk + m.mute[2] * fk * fk);
            }
            if self.rel > 0.0 {
                s += self.rel * cx.rel_scale * (m.rel[0] + m.rel[1] * fk);
            }
            if self.touch > 0.0 {
                s += self.touch * 750.0 * (n * PI / node).sin().powi(2);
            }
            if self.choke > 0.0 {
                s += self.choke * 1200.0 * (n * PI * self.beta_e).sin().powi(2);
            }
            if self.grip_cur > 0.0 {
                s += self.grip_cur * (n * PI * self.beta_e).sin().powi(2);
            }
            if self.ghost {
                s += 450.0 + 500.0 * fk;
            }
            s += dead_fret * (30.0 + 200.0 * fk) + 1.5 * self.slide_speed;
            let r = (-s * k_db).exp();
            let w = TWO_PI * f / cx.fs;
            self.cr[i] = (r * w.cos()) as f32;
            self.ci[i] = (r * w.sin()) as f32;
            // electric: DI low cut; upright: the body stops radiating below its air resonance
            let x = (f / m.shelf[0]).powf(2.0 * m.shelf[2]);
            let sh = ((lvl * lvl + x) / (1.0 + x)).sqrt();
            let pu = if self.bridge {
                1.0 / (1.0 + b * n * n).sqrt()
            } else {
                (g1 * (n * PI * x1).sin() + g2 * (n * PI * x2).sin()) * (-0.5 * (PI * n * ap).powi(2)).exp()
            };
            self.gout[i] = (pu * sh) as f32;
            let gc = (n * PI * xc).sin();
            self.gcon[i] = gc as f32;
            if i < NC {
                self.dcon[i] = (gc * w1 / w) as f32;
                ksum += gc * gc * w1 / w;
                vsum += gc * gc;
            }
            if i < NH {
                // the other polarization sees a slightly different termination at the bridge
                let wh = w * (1.0 + 0.0009 / n.sqrt());
                let rh = (-s * 0.8 * k_db).exp();
                self.hcr[i] = (rh * wh.cos()) as f32;
                self.hci[i] = (rh * wh.sin()) as f32;
            }
        }
        for i in n_act..self.n {
            self.re[i] = 0.0;
            self.im[i] = 0.0;
        }
        self.n = n_act;
        // one-sided barrier: as stiff as the explicit update allows
        self.con_k = (0.45 / ksum.max(1e-9)) as f32;
        self.con_c = (0.6 / vsum.max(1e-9)) as f32;
        // the fret plane rises away from the stopping point
        self.con_h0 = cx.clear * (1.0 - 0.8 * proud) * (1.0 - xc) / 0.0561;
        self.con_h = self.con_h0 as f32;
        self.con_on = cx.buzz;
    }

    #[inline]
    fn force(&mut self) -> f32 {
        match self.stage {
            1 => {
                let u = self.exc_t / self.exc_pull;
                self.exc_t += 1.0;
                if self.exc_t >= self.exc_pull {
                    self.stage = 2;
                    self.exc_t = 0.0;
                }
                self.exc_f * 0.5 * (1.0 - (std::f32::consts::PI * u).cos())
            }
            2 => {
                let u = self.exc_t / self.exc_rel;
                self.exc_t += 1.0;
                if self.exc_t >= self.exc_rel {
                    self.stage = 0;
                }
                if self.strike { self.exc_f * (std::f32::consts::PI * u).sin() } else { self.exc_f * (1.0 - u) }
            }
            _ => 0.0,
        }
    }

    /// One output sample of pickup voltage (or bridge force for the upright).
    #[inline]
    fn sample(&mut self) -> f32 {
        let f = self.force();
        let n = self.n;
        {
            let (re, im) = (&mut self.re[..n], &mut self.im[..n]);
            let (cr, ci, gin) = (&self.cr[..n], &self.ci[..n], &self.gin[..n]);
            for i in 0..n {
                let (a, b) = (re[i], im[i]);
                re[i] = a * cr[i] - b * ci[i] + gin[i] * f;
                im[i] = a * ci[i] + b * cr[i];
            }
        }
        if self.hit_wait >= 0 {
            if self.hit_wait > 0 {
                self.hit_wait -= 1;
            } else {
                let fh = self.hit_f * (std::f32::consts::PI * self.hit_t / HIT_LEN as f32).sin();
                for i in 0..n {
                    self.re[i] += self.gcon[i] * fh;
                }
                self.hit_t += 1.0;
                if self.hit_t >= HIT_LEN as f32 {
                    self.hit_wait = -1;
                    self.throw = 0.0;
                    self.dirty = true;
                }
            }
        }
        if self.con_on {
            let nc = n.min(NC);
            let y = dot(&self.dcon[..nc], &self.im[..nc]);
            let pen = -self.con_h - y;
            let prev = self.pen_prev;
            self.pen_prev = pen;
            if pen > 0.0 {
                // inelastic: the fret stops the string's approach (it wraps, it does not bounce)
                let vc = dot(&self.gcon[..nc], &self.re[..nc]);
                let fc = self.con_k * pen * if pen >= prev { 1.0 } else { 0.35 } + self.con_c * (-vc).max(0.0);
                for i in 0..n {
                    self.re[i] += self.gcon[i] * fc;
                }
            }
        }
        let mut out = if self.bridge { dot(&self.gout[..n], &self.im[..n]) } else { dot(&self.gout[..n], &self.re[..n]) };
        if self.pol > 0.0 {
            let nh = n.min(NH);
            let fp = f * self.pol;
            let mut acc = 0.0;
            for i in 0..nh {
                let (a, b) = (self.hre[i], self.him[i]);
                self.hre[i] = a * self.hcr[i] - b * self.hci[i] + self.gin[i] * fp;
                self.him[i] = a * self.hci[i] + b * self.hcr[i];
                acc += self.gout[i] * if self.bridge { self.him[i] } else { self.hre[i] };
            }
            out += 0.4 * acc;
        }
        self.peak = self.peak.max(out.abs());
        self.age += 1;
        out
    }
}

/// Everything wear changes, precomputed so that a mint instrument takes no extra path.
#[derive(Clone, Copy, Default)]
struct WearFx {
    on: bool,
    hum: f64,
    crackle: f64,
    rattle: f64,
    exciter: f64,
    buzz: f64,
    warp: f64,
    loss: f64,
    structure: f64,
}

pub struct BassSynth {
    fs: f64,
    pub params: BassParams,
    model: Model,
    strings: [BassVoice; 6],
    cx: Ctx,
    ctl_phase: usize,
    // electronics
    coil: Biquad,
    tone_lp: OnePole,
    eq: [Biquad; 3],
    eq_on: bool,
    dc: DcBlocker,
    cab: [Biquad; 4],
    noise_hp: Biquad,
    vol_s: f64,
    drive_s: f64,
    cab_s: f64,
    elec: [f64; 8],
    amb_on: bool,
    // upright body
    body: [Biquad; 8],
    body_hp: Biquad,
    ambience: StageAmbience,
    rng: Rng,
    wear: Wear,
    wfx: WearFx,
    hum_phase: f64,
    crackle_bp: Biquad,
    rattle_bp: Biquad,
    squeak: f64,
    // MIDI state
    pub pitch_bend_range: f64,
    wheel: f64,
    pressure: f64,
    micro: [f64; 12],
    ks_ghost: bool,
    ks_harm: bool,
    ks_hopo: bool,
    auto_slap_pop: bool,
    finger: u32,
    last_voice: usize,
    rel_vel: f64,
}

impl BassSynth {
    pub fn new(kind: BassKind, fs: f64, seed: u64) -> Self {
        let params = BassParams::for_kind(kind);
        let model = Model::for_kind(kind);
        let mut strings: [BassVoice; 6] = std::array::from_fn(|i| BassVoice::new(fs, i, model.open[i], seed ^ (0x11 * (i as u64 + 1))));
        for s in &mut strings {
            s.bridge = model.upright;
        }
        let cx = Ctx {
            fs,
            a4: 440.0,
            micro: [0.0; 12],
            bend_st: 0.0,
            slide_st: 0.0,
            vib_depth: 0.0,
            vib_rate: 5.5,
            mute: 0.0,
            clear: 1.0,
            buzz: false,
            pu_g: [model.pu[0][1], model.pu[1][1]],
            pu_shift: 0.0,
            ap: model.ap,
            loss_hf: 1.0,
            loss_lf: 1.0,
            b_scale: 1.0,
            rel_scale: 1.0,
            slide_rate: 60.0,
            let_ring: false,
            w_detune: [0.0; 6],
            w_inton: 0.0,
            w_false: 0.0,
            w_dead: 0.0,
            w_fretbuzz: 0.0,
            w_seed: 1,
        };
        let mut s = Self {
            fs,
            params,
            model,
            strings,
            cx,
            ctl_phase: 0,
            coil: Biquad::bypass(),
            tone_lp: OnePole::new(),
            eq: [Biquad::bypass(); 3],
            eq_on: false,
            dc: DcBlocker::new(fs, 12.0),
            cab: [
                Biquad::highpass(fs, 52.0, 0.8),
                Biquad::peaking(fs, 95.0, 1.1, 5.0),
                Biquad::peaking(fs, 2400.0, 1.2, 3.0),
                Biquad::lowpass(fs, 4200.0, 0.8),
            ],
            noise_hp: Biquad::highpass(fs, 70.0, 0.7),
            vol_s: 1.0,
            drive_s: 0.0,
            cab_s: 0.0,
            elec: [-1.0; 8],
            amb_on: false,
            body: std::array::from_fn(|i| Biquad::bandpass_peak(fs, model.body[i][0], model.body[i][1])),
            body_hp: Biquad::highpass(fs, 30.0, 0.7),
            ambience: StageAmbience::new(fs),
            rng: Rng::new(seed ^ 0xF1A6),
            wear: Wear::default(),
            wfx: WearFx::default(),
            hum_phase: 0.0,
            crackle_bp: Biquad::bandpass_peak(fs, 2800.0, 1.2),
            rattle_bp: Biquad::bandpass_peak(fs, 1900.0, 2.5),
            squeak: 0.0,
            pitch_bend_range: 2.0,
            wheel: 0.0,
            pressure: 0.0,
            micro: [0.0; 12],
            ks_ghost: false,
            ks_harm: false,
            ks_hopo: false,
            auto_slap_pop: false,
            finger: 0,
            last_voice: 0,
            rel_vel: 0.5,
        };
        s.target_ctx(true);
        s.update_electronics(true);
        s
    }

    /// Map the panel onto physical quantities. `snap` skips the smoothing (at build / panic).
    fn target_ctx(&mut self, snap: bool) {
        let p = &self.params;
        let m = &self.model;
        let w = &self.wfx;
        let b = p.pickup_blend.clamp(0.0, 1.0);
        let g2 = m.pu[1][1];
        let h = 4f64.powf(p.pickup_height - 0.5); // closer pickup: more output, tighter aperture
        let t = Ctx {
            fs: self.fs,
            a4: p.tuning_hz,
            micro: self.micro,
            bend_st: p.bend * 4.0 + if p.wheel_slide { 0.0 } else { self.wheel * self.pitch_bend_range },
            slide_st: if p.wheel_slide { self.wheel * self.pitch_bend_range } else { 0.0 },
            vib_depth: (p.vibrato_depth + self.pressure).min(1.0) * 0.46,
            vib_rate: 4.1 * 4f64.powf(p.vibrato_rate - 0.5),
            mute: if p.articulation == BassArticulation::PalmMute { p.palm_mute.max(0.85) } else { p.palm_mute },
            clear: 0.03 * 25f64.powf(p.fret_action - 0.5) * if w.on { (1.0 - 0.85 * w.buzz) * (1.0 - 0.5 * w.warp) } else { 1.0 },
            buzz: p.fret_action < 0.45 || (w.on && (w.buzz > 0.0 || w.warp > 0.0)),
            pu_g: [m.pu[0][1] * (2.0 - 2.0 * b).min(1.0) * h, (g2 * (2.0 * b).min(1.0) + (1.0 - g2.abs()) * (2.0 * b - 1.0).max(0.0)) * h],
            pu_shift: (p.pickup_pos - 0.5) * 0.08,
            ap: m.ap * 2f64.powf(1.0 - 2.0 * p.pickup_height),
            loss_hf: 8f64.powf(p.age) * 4f64.powf(0.5 - p.sustain) * 3f64.powf(0.5 - p.gauge) * if w.on { 1.0 + 5.0 * w.loss } else { 1.0 },
            loss_lf: 6f64.powf(0.5 - p.sustain) * if w.on { 1.0 + 2.0 * w.loss } else { 1.0 },
            b_scale: 4f64.powf(p.gauge - 0.5),
            rel_scale: 6f64.powf(p.release - 0.5) * (0.5 + self.rel_vel),
            slide_rate: 11.0 * 4f64.powf(1.0 - p.slide_time.clamp(0.0, 1.0)),
            let_ring: p.let_ring,
            w_detune: self.cx.w_detune,
            w_inton: self.cx.w_inton,
            w_false: self.cx.w_false,
            w_dead: self.cx.w_dead,
            w_fretbuzz: self.cx.w_fretbuzz,
            w_seed: self.cx.w_seed,
        };
        let c = &mut self.cx;
        let k = if snap { 1.0 } else { 1.0 - (-(CTL as f64) / (0.012 * self.fs)).exp() };
        let mut moved = false;
        let mut go = |x: &mut f64, y: f64| {
            if (*x - y).abs() > 1e-9 * (1.0 + y.abs()) {
                *x = if (*x - y).abs() < 1e-6 * (1.0 + y.abs()) { y } else { *x + k * (y - *x) };
                moved = true;
            }
        };
        go(&mut c.a4, t.a4);
        go(&mut c.bend_st, t.bend_st);
        go(&mut c.slide_st, t.slide_st);
        go(&mut c.vib_depth, t.vib_depth);
        go(&mut c.vib_rate, t.vib_rate);
        go(&mut c.clear, t.clear);
        go(&mut c.pu_g[0], t.pu_g[0]);
        go(&mut c.pu_g[1], t.pu_g[1]);
        go(&mut c.pu_shift, t.pu_shift);
        go(&mut c.ap, t.ap);
        go(&mut c.loss_hf, t.loss_hf);
        go(&mut c.loss_lf, t.loss_lf);
        go(&mut c.b_scale, t.b_scale);
        go(&mut c.rel_scale, t.rel_scale);
        for i in 0..12 {
            go(&mut c.micro[i], t.micro[i]);
        }
        c.mute = t.mute;
        c.slide_rate = t.slide_rate;
        if c.buzz != t.buzz || c.let_ring != t.let_ring {
            moved = true;
        }
        c.buzz = t.buzz;
        c.let_ring = t.let_ring;
        if moved {
            for s in &mut self.strings {
                s.dirty = true;
            }
        }
    }

    /// Filters follow the knobs through a short slew, so turning them never steps.
    fn update_electronics(&mut self, snap: bool) {
        let p = self.params;
        let target = [p.tone, p.cable, p.eq[0], p.eq[1], p.eq[2], p.ambience, p.body[0], p.body[1]];
        let k = if snap { 1.0 } else { 1.0 - (-(CTL as f64) / (0.03 * self.fs)).exp() };
        let mut moved = snap;
        for (x, t) in self.elec.iter_mut().zip(target) {
            if (*x - t).abs() > 1e-9 {
                *x = if (*x - t).abs() < 1e-4 { t } else { *x + k * (t - *x) };
                moved = true;
            }
        }
        if !moved {
            return;
        }
        let [tone, cable, eb, em, et, amb, size, damp] = self.elec;
        let m = &self.model;
        // cable capacitance pulls the coil resonance down and sharpens it
        let f_res = m.coil[0] * 6.5f64.powf(0.5 - cable);
        let q = m.coil[1] * 2.5f64.powf(cable - 0.5) * (0.35 + 0.65 * tone);
        self.coil.set_coeffs_from(Biquad::lowpass(self.fs, f_res.min(0.45 * self.fs), q));
        self.tone_lp.set_cutoff(self.fs, 300.0 * (20_000.0f64 / 300.0).powf(tone));
        if m.upright {
            for (i, f) in self.body.iter_mut().enumerate() {
                let [hz, q, ..] = m.body[i];
                f.set_coeffs_from(Biquad::bandpass_peak(self.fs, hz * 1.6f64.powf(0.5 - size), q * 4f64.powf(0.5 - damp)));
            }
        }
        self.eq_on = [eb, em, et] != [0.5; 3];
        self.eq[0].set_coeffs_from(Biquad::peaking(self.fs, 70.0, 0.6, 24.0 * (eb - 0.5)));
        self.eq[1].set_coeffs_from(Biquad::peaking(self.fs, 500.0, 0.7, 24.0 * (em - 0.5)));
        self.eq[2].set_coeffs_from(Biquad::peaking(self.fs, 3200.0, 0.5, 24.0 * (et - 0.5)));
        self.amb_on = amb > 0.0;
        if self.amb_on {
            self.ambience.amount = amb;
            self.ambience.room_size = if m.upright { 0.85 } else { 0.55 };
            self.ambience.update();
        }
    }

    /// The string and fret a note is played at: nearest the left-hand position.
    fn choose_string(&self, note: u8) -> (usize, f64) {
        let pos = self.params.lh_pos * LH_FRETS;
        let mut best = (0usize, f64::MAX);
        for i in 0..self.model.n_str {
            let fret = note as i32 - self.model.open[i] as i32;
            if !(0..=MAX_FRET).contains(&fret) {
                continue;
            }
            let st = &self.strings[i];
            let busy = if st.held && st.key != Some(note) { 100.0 } else { 0.0 };
            // the hand spans upward from its position; reaching back below it is the last resort
            let d = fret as f64 - pos.round();
            let cost = if d >= 0.0 { d } else { 50.0 - d } + busy;
            if cost < best.1 {
                best = (i, cost);
            }
        }
        if best.1 == f64::MAX {
            let i = if note < self.model.open[0] { 0 } else { self.model.n_str - 1 };
            return (i, note as f64 - self.model.open[i] as f64);
        }
        (best.0, note as f64 - self.model.open[best.0] as f64)
    }

    fn keyswitch(&mut self, note: u8, on: bool) -> bool {
        if note >= self.model.open[0] {
            return false;
        }
        match note {
            10 => self.ks_ghost = on,
            12 => self.ks_hopo = on,
            17 => self.ks_harm = on,
            13 | 15 | 18 if on => {
                self.auto_slap_pop = note == 18;
                self.params.articulation = match note {
                    13 => BassArticulation::Finger,
                    15 => BassArticulation::Pick,
                    _ => BassArticulation::Slap,
                };
            }
            // upright: slap of the hand on the fingerboard, and a hand stopping all strings
            25 if on && self.model.upright => self.hand_slap(0.7),
            27 if on && self.model.upright => {
                // the flat hand lands on all strings: they stop, with a soft thud
                let ringing: [bool; 6] = std::array::from_fn(|i| self.strings[i].active);
                self.hand_slap(0.12);
                for (s, r) in self.strings.iter_mut().zip(ringing) {
                    s.ghost = !r;
                    s.rel = 1.0;
                }
            }
            _ => return note < 20 || self.model.upright,
        }
        true
    }

    pub fn note_on(&mut self, note: u8, velocity: u8) {
        if velocity == 0 {
            self.note_off(note);
            return;
        }
        if self.keyswitch(note, true) {
            return;
        }
        let vel = (velocity as f64 / 127.0).clamp(0.02, 1.0);
        let p = self.params;
        let legato = p.hopo || self.ks_hopo || p.legato_slide;
        if legato {
            let v = &mut self.strings[self.last_voice];
            let fret = note as i32 - v.open_midi as i32;
            if v.active && v.held && v.key != Some(note) && (0..=MAX_FRET).contains(&fret) {
                v.legato(note, fret as f64, p.legato_slide, vel, &self.model);
                return;
            }
        }
        let (idx, fret) = self.choose_string(note);
        let mut art = p.articulation;
        if self.auto_slap_pop && art == BassArticulation::Slap && idx + 2 >= self.model.n_str {
            art = BassArticulation::Pop;
        }
        let ghost = self.ks_ghost || art == BassArticulation::GhostNote;
        let node = if self.ks_harm || art == BassArticulation::Harmonic { p.harmonic_node.max(1) } else { p.harmonic_node };
        let m = &self.model;
        let e = match art {
            BassArticulation::Pick => m.pick,
            BassArticulation::Slap => m.slap,
            BassArticulation::Pop => m.pop,
            _ => m.fing,
        };
        // the two plucking fingers alternate and never land in quite the same place
        let alt = (self.finger & 1) as f64;
        self.finger += 1;
        let wex = if self.wfx.on { self.wfx.exciter } else { 0.0 };
        let sc = p.scatter * 2.0 + 3.0 * wex;
        let beta = m.pluck[0] + m.pluck[1] * p.pluck_pos + m.pluck[2] * p.pluck_pos * p.pluck_pos + sc * (0.012 * alt + 0.004 * self.rng.next_bipolar());
        let hard = 4f64.powf(0.5 - p.hardness) * (1.0 + sc * 0.06 * self.rng.next_bipolar()) * (1.0 + 0.8 * wex);
        self.cx.w_seed = self.wear.seed;
        let (m, cx) = (self.model, self.cx);
        self.strings[idx].pluck(&m, &cx, note, fret, vel, &e, beta, hard, (8f64.powf(p.width - 0.5), 0.03 * (p.width - 0.5).max(0.0)), node, ghost, p.pluck_angle);
        self.last_voice = idx;
        if self.wfx.on && m.upright {
            self.squeak = self.wfx.structure * vel;
        }
    }

    pub fn note_off(&mut self, note: u8) {
        if self.keyswitch(note, false) {
            return;
        }
        for st in &mut self.strings {
            if st.key == Some(note) {
                st.release();
            }
        }
    }

    pub fn pitch_bend(&mut self, value_14bit: u16) {
        self.wheel = (value_14bit as f64 - 8192.0) / 8192.0;
    }

    pub fn control_change(&mut self, cc: u8, value: u8) {
        if cc == 120 || cc == 123 {
            self.panic();
            return;
        }
        if cc == 85 {
            // wheel mode: off = string bend, on = slide along the frets
            self.params.wheel_slide = value >= 64;
            return;
        }
        if let Some(c) = controls_for(self.params.kind).iter().find(|c| c.cc == Some(cc)) {
            self.set_control(c.id, value as f64 / 127.0);
        }
    }

    pub fn panic(&mut self) {
        for st in &mut self.strings {
            st.silence();
        }
        self.target_ctx(true);
    }

    pub fn render_stereo(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let len = out_l.len().min(out_r.len());
        let p = self.params;
        let upright = self.model.upright;
        let vol_t = (p.volume * 1.27).powi(2);
        let ks = 1.0 - (-1.0 / (0.01 * self.fs)).exp();
        let wfx = self.wfx;
        for i in 0..len {
            if self.ctl_phase == 0 {
                self.update_electronics(false);
                self.target_ctx(false);
                let (m, cx) = (self.model, self.cx);
                for st in &mut self.strings {
                    if st.active {
                        st.tick(&m, &cx);
                    }
                }
            }
            self.ctl_phase = (self.ctl_phase + 1) % CTL;
            let mut sum = 0.0f32;
            for st in &mut self.strings {
                if st.active {
                    sum += st.sample();
                }
            }
            let mut x = sum as f64;
            self.vol_s += ks * (vol_t - self.vol_s);
            self.drive_s += ks * (p.tube_drive - self.drive_s);
            self.cab_s += ks * (p.cab_mix - self.cab_s);
            let (mut l, mut r);
            if upright {
                let xb = self.body_hp.process(x);
                l = 0.0;
                r = 0.0;
                for (k, f) in self.body.iter_mut().enumerate() {
                    let y = f.process(xb);
                    l += y * self.model.body[k][2];
                    r += y * self.model.body[k][2] * self.model.body[k][3];
                }
                if wfx.on {
                    let (dl, dr) = self.worn_upright(l + r);
                    l += dl;
                    r += dr;
                }
                l = self.tone_lp.process(l);
                r = l + (r - l) * 2.0 * p.body[2];
                if self.eq_on {
                    let mid = 0.5 * (l + r);
                    let mut y = mid;
                    for f in &mut self.eq {
                        y = f.process(y);
                    }
                    l += y - mid;
                    r += y - mid;
                }
            } else {
                if wfx.on {
                    x += self.worn_electric(x);
                }
                x = self.tone_lp.process(self.coil.process(x));
                if self.eq_on {
                    for f in &mut self.eq {
                        x = f.process(x);
                    }
                }
                if self.drive_s > 1e-4 {
                    let d = self.drive_s;
                    let g = 1.0 + 24.0 * d * d;
                    let bias = 0.15 * d;
                    let y = self.dc.process(((g * x * 4.0 + bias).tanh() - bias.tanh()) / (4.0 * g.powf(0.6)));
                    x += d.min(0.25) * 4.0 * (y - x);
                }
                if self.cab_s > 1e-4 {
                    let mut y = x;
                    for f in &mut self.cab {
                        y = f.process(y);
                    }
                    x += self.cab_s * (y - x);
                }
                l = x;
                r = x;
            }
            l *= self.vol_s;
            r *= self.vol_s;
            if self.amb_on {
                (l, r) = self.ambience.process_stereo(l, r);
            }
            out_l[i] = soft_limit(l as f32);
            out_r[i] = soft_limit(r as f32);
        }
    }

    /// Hum from failed shielding, crackling pots and a rattling bridge saddle.
    fn worn_electric(&mut self, x: f64) -> f64 {
        let w = self.wfx;
        self.hum_phase += 50.0 / self.fs;
        if self.hum_phase > 1.0 {
            self.hum_phase -= 1.0;
        }
        let ph = TWO_PI * self.hum_phase;
        let hum = w.hum * (ph.sin() + 0.5 * (3.0 * ph).sin() + 0.3 * (5.0 * ph).sin() + 0.2 * (7.0 * ph + 0.7).sin());
        let click = if self.rng.next_unipolar() < w.crackle * 40.0 / self.fs { self.rng.next_bipolar() } else { 0.0 };
        let crackle = self.crackle_bp.process(click) * 0.25 * w.crackle;
        // the loose saddle chatters when the string pushes hard on it
        let over = (x.abs() - 0.05 / (0.2 + w.rattle)).max(0.0);
        let rattle = self.rattle_bp.process(over * self.rng.next_bipolar()) * 2.0 * w.rattle;
        self.noise_hp.process(hum + crackle + rattle)
    }

    /// Open seam buzzing against the ribs, and the endpin creaking as the player digs in.
    fn worn_upright(&mut self, x: f64) -> (f64, f64) {
        let w = self.wfx;
        let over = (x.abs() - 0.03 / (0.2 + w.rattle)).max(0.0);
        let seam = self.rattle_bp.process(over * self.rng.next_bipolar()) * 3.0 * w.rattle;
        let sq = if self.squeak > 1e-4 {
            self.squeak *= 1.0 - 14.0 / self.fs;
            self.hum_phase += (900.0 + 600.0 * self.squeak) / self.fs;
            self.squeak * 0.02 * (TWO_PI * self.hum_phase).sin() * self.rng.next_unipolar()
        } else {
            0.0
        };
        let n = self.crackle_bp.process(seam + sq);
        (n, -0.6 * n)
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

impl BassSynth {
    /// Upright: the open hand slapping strings against the fingerboard (percussive, unpitched).
    fn hand_slap(&mut self, gain: f64) {
        let (m, cx) = (self.model, self.cx);
        let e = Exc { beta: 0.42, gain, throw: 0.0, ..m.slap };
        for i in 0..m.n_str {
            self.strings[i].pluck(&m, &cx, 0, 0.0, 0.8, &e, 0.42, 1.0, (1.0, 0.0), 0, true, 0.0);
            self.strings[i].key = None;
            self.strings[i].held = false;
        }
    }
}

// ---------------------------------------------------------------------------
// Suite interface
// ---------------------------------------------------------------------------

use ControlGroup::{Excitation as Ex, Mechanics as Me, Performance as Pe, Resonator as Rs, Space as Sp};

macro_rules! common_controls {
    ($($tail:expr),* $(,)?) => {
        &[
            ControlSpec::new("vibrato_depth", "Vibrato", Pe, Some(1)),
            ControlSpec::new("pluck_position", "Pluck Position", Ex, Some(3)),
            ControlSpec::new("lh_position", "Left Hand Position", Pe, Some(4)),
            ControlSpec::bipolar("bend", "Bend", Pe, Some(5)),
            ControlSpec::new("volume", "Volume", Me, Some(7)),
            ControlSpec::new("mute", "Palm Mute", Pe, Some(9)),
            ControlSpec::new("let_ring", "Let Ring", Pe, Some(64)),
            ControlSpec::new("legato_slide", "Legato Slide", Pe, Some(65)),
            ControlSpec::new("articulation", "Articulation", Pe, Some(72)),
            ControlSpec::new("tone", "Tone", Me, Some(74)),
            ControlSpec::new("ambience", "Ambience", Sp, Some(91)),
            ControlSpec::new("hopo", "Hammer-On / Pull-Off", Pe, Some(14)),
            ControlSpec::new("harmonic_node", "Harmonic Node", Pe, Some(15)),
            ControlSpec::new("pluck_hardness", "Pluck Hardness", Ex, Some(16)),
            ControlSpec::new("pluck_width", "Contact Width", Ex, Some(17)),
            ControlSpec::new("finger_scatter", "Finger Alternation", Ex, Some(18)),
            ControlSpec::new("pluck_angle", "Pluck Angle", Ex, Some(19)),
            ControlSpec::new("string_gauge", "String Gauge", Rs, Some(20)),
            ControlSpec::new("string_age", "String Age", Rs, Some(21)),
            ControlSpec::new("sustain", "Sustain", Rs, Some(22)),
            ControlSpec::new("release_damping", "Release Damping", Pe, Some(23)),
            ControlSpec::new("action", "Action", Me, Some(24)),
            ControlSpec::bipolar("eq_bass", "EQ Bass", Me, Some(25)),
            ControlSpec::bipolar("eq_mid", "EQ Mid", Me, Some(26)),
            ControlSpec::bipolar("eq_treble", "EQ Treble", Me, Some(27)),
            $($tail),*
        ]
    };
}

pub static CONTROLS: &[ControlSpec] = common_controls![
    ControlSpec::new("pickup_blend", "Pickup Blend", Me, Some(75)),
    ControlSpec::new("drive", "Drive", Me, Some(77)),
    ControlSpec::bipolar("pickup_position", "Pickup Position", Me, Some(28)),
    ControlSpec::bipolar("pickup_height", "Pickup Height", Me, Some(29)),
    ControlSpec::bipolar("cable_load", "Cable Load", Me, Some(30)),
    ControlSpec::new("cab", "Cabinet", Me, Some(31)),
];

pub static UPRIGHT_CONTROLS: &[ControlSpec] = common_controls![
    ControlSpec::bipolar("body_size", "Body Size", Rs, Some(28)),
    ControlSpec::bipolar("body_damping", "Body Damping", Rs, Some(29)),
    ControlSpec::bipolar("mic_spread", "Mic Spread", Sp, Some(30)),
];

fn controls_for(kind: BassKind) -> &'static [ControlSpec] {
    if kind == BassKind::Upright { UPRIGHT_CONTROLS } else { CONTROLS }
}

impl PmsInstrument for BassSynth {
    fn note_on(&mut self, note: u8, velocity: u8) {
        BassSynth::note_on(self, note, velocity);
    }
    fn note_off(&mut self, note: u8) {
        self.rel_vel = 0.5;
        BassSynth::note_off(self, note);
    }
    fn note_off_velocity(&mut self, note: u8, velocity: u8) {
        // a quick lift damps the string faster
        self.rel_vel = velocity as f64 / 127.0;
        BassSynth::note_off(self, note);
    }
    fn control_change(&mut self, cc: u8, value: u8) {
        BassSynth::control_change(self, cc, value);
    }
    fn pitch_bend(&mut self, value_14bit: u16) {
        BassSynth::pitch_bend(self, value_14bit);
    }
    fn set_bend_range(&mut self, semitones: f64) {
        self.pitch_bend_range = semitones;
    }
    fn channel_pressure(&mut self, v: f64) {
        self.pressure = v.clamp(0.0, 1.0);
    }
    fn poly_pressure(&mut self, note: u8, v: f64) {
        // leaning into a held note: finger vibrato on that string
        if self.strings.iter().any(|s| s.key == Some(note)) {
            self.pressure = v.clamp(0.0, 1.0);
        }
    }
    fn note_bend(&mut self, note: u8, semitones: f64) {
        for s in &mut self.strings {
            if s.key == Some(note) {
                s.bend = semitones;
                s.dirty = true;
            }
        }
    }
    fn note_timbre(&mut self, _note: u8, v: f64) {
        self.params.pluck_pos = v.clamp(0.0, 1.0);
    }
    fn controls(&self) -> &'static [ControlSpec] {
        controls_for(self.params.kind)
    }
    fn set_control(&mut self, id: &str, norm: f64) -> bool {
        let v = norm.clamp(0.0, 1.0);
        let p = &mut self.params;
        match id {
            "vibrato_depth" => p.vibrato_depth = v,
            "pluck_position" => p.pluck_pos = v,
            "lh_position" => p.lh_pos = v,
            "bend" => p.bend = 2.0 * v - 1.0,
            "volume" => p.volume = v,
            "mute" => p.palm_mute = v,
            "let_ring" => p.let_ring = v >= 0.5,
            "legato_slide" => {
                p.legato_slide = v >= 0.5;
                p.slide_time = v;
            }
            "articulation" => p.articulation = BassArticulation::ALL[(v * 6.0).round() as usize],
            "tone" => p.tone = v,
            "ambience" => p.ambience = v,
            "hopo" => p.hopo = v >= 0.5,
            "harmonic_node" => p.harmonic_node = (v * 4.0).round() as u8,
            "pluck_hardness" => p.hardness = v,
            "pluck_width" => p.width = v,
            "finger_scatter" => p.scatter = v,
            "pluck_angle" => p.pluck_angle = v,
            "string_gauge" => p.gauge = v,
            "string_age" => p.age = v,
            "sustain" => p.sustain = v,
            "release_damping" => p.release = v,
            "action" => p.fret_action = v,
            "eq_bass" => p.eq[0] = v,
            "eq_mid" => p.eq[1] = v,
            "eq_treble" => p.eq[2] = v,
            "pickup_blend" if p.kind != BassKind::Upright => p.pickup_blend = v,
            "drive" if p.kind != BassKind::Upright => p.tube_drive = v,
            "pickup_position" if p.kind != BassKind::Upright => p.pickup_pos = v,
            "pickup_height" if p.kind != BassKind::Upright => p.pickup_height = v,
            "cable_load" if p.kind != BassKind::Upright => p.cable = v,
            "cab" if p.kind != BassKind::Upright => p.cab_mix = v,
            "body_size" if p.kind == BassKind::Upright => p.body[0] = v,
            "body_damping" if p.kind == BassKind::Upright => p.body[1] = v,
            "mic_spread" if p.kind == BassKind::Upright => p.body[2] = v,
            _ => return false,
        }
        true
    }
    fn get_control(&self, id: &str) -> Option<f64> {
        let p = &self.params;
        let b = |x: bool| if x { 1.0 } else { 0.0 };
        let up = p.kind == BassKind::Upright;
        Some(match id {
            "vibrato_depth" => p.vibrato_depth,
            "pluck_position" => p.pluck_pos,
            "lh_position" => p.lh_pos,
            "bend" => 0.5 * (p.bend + 1.0),
            "volume" => p.volume,
            "mute" => p.palm_mute,
            "let_ring" => b(p.let_ring),
            "legato_slide" => if p.legato_slide { p.slide_time.max(0.5) } else { p.slide_time.min(0.499) },
            "articulation" => BassArticulation::ALL.iter().position(|a| *a == p.articulation).unwrap_or(0) as f64 / 6.0,
            "tone" => p.tone,
            "ambience" => p.ambience,
            "hopo" => b(p.hopo),
            "harmonic_node" => p.harmonic_node as f64 / 4.0,
            "pluck_hardness" => p.hardness,
            "pluck_width" => p.width,
            "finger_scatter" => p.scatter,
            "pluck_angle" => p.pluck_angle,
            "string_gauge" => p.gauge,
            "string_age" => p.age,
            "sustain" => p.sustain,
            "release_damping" => p.release,
            "action" => p.fret_action,
            "eq_bass" => p.eq[0],
            "eq_mid" => p.eq[1],
            "eq_treble" => p.eq[2],
            "pickup_blend" if !up => p.pickup_blend,
            "drive" if !up => p.tube_drive,
            "pickup_position" if !up => p.pickup_pos,
            "pickup_height" if !up => p.pickup_height,
            "cable_load" if !up => p.cable,
            "cab" if !up => p.cab_mix,
            "body_size" if up => p.body[0],
            "body_damping" if up => p.body[1],
            "mic_spread" if up => p.body[2],
            _ => return None,
        })
    }
    fn set_wear(&mut self, wear: Wear) {
        self.wear = wear;
        let lv = |d| wear.level(d);
        let (t, n, st) = (lv(WearDomain::Tuning), lv(WearDomain::Noise), lv(WearDomain::Structure));
        self.wfx = WearFx {
            on: !wear.is_mint(),
            hum: 0.003 * n * n,
            crackle: n * n,
            rattle: st,
            exciter: lv(WearDomain::Exciter),
            buzz: n,
            warp: st,
            loss: lv(WearDomain::Loss),
            structure: st,
        };
        for i in 0..6 {
            self.cx.w_detune[i] = 9.0 * t * wear.part_gauss(i as u32, 1);
        }
        self.cx.w_inton = 1.2 * t * wear.part(40, 2);
        self.cx.w_false = lv(WearDomain::Loss);
        self.cx.w_dead = lv(WearDomain::Loss);
        self.cx.w_fretbuzz = n;
        self.cx.w_seed = wear.seed;
        for s in &mut self.strings {
            s.dirty = true;
        }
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
        BassSynth::panic(self);
    }
    fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        self.render_stereo(out_l, out_r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 48_000.0;
    const KINDS: [BassKind; 7] = [
        BassKind::PBass,
        BassKind::JBass,
        BassKind::MusicMan,
        BassKind::Fretless,
        BassKind::Upright,
        BassKind::ViolinBass,
        BassKind::Imperial6,
    ];

    fn render(b: &mut BassSynth, n: usize) -> Vec<f32> {
        let (mut l, mut r) = (vec![0f32; n], vec![0f32; n]);
        b.render_stereo(&mut l, &mut r);
        l
    }

    /// Frequency of the strongest of the first four partials, divided by its index.
    fn f0_of(x: &[f32], f_nom: f64, b: f64) -> f64 {
        let n = x.len();
        let amp = |f: f64| {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, v) in x.iter().enumerate() {
                let w = 0.5 - 0.5 * (TWO_PI * i as f64 / n as f64).cos();
                let ph = TWO_PI * f * i as f64 / FS;
                re += w * *v as f64 * ph.cos();
                im += w * *v as f64 * ph.sin();
            }
            re * re + im * im
        };
        let (mut best, mut bk) = (0.0, 1.0);
        for k in 1..=4 {
            let a = amp(k as f64 * f_nom);
            if a > best {
                best = a;
                bk = k as f64;
            }
        }
        let stretch = (1.0 + b * bk * bk).sqrt();
        let (mut lo, mut hi) = (bk * f_nom * 0.985, bk * f_nom * 1.015);
        for _ in 0..40 {
            let (a, c) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
            if amp(a) < amp(c) { lo = a } else { hi = c }
        }
        0.5 * (lo + hi) / bk / stretch
    }

    #[test]
    fn every_note_speaks_in_tune_at_all_dynamics() {
        for kind in KINDS {
            let (lo, hi) = if kind == BassKind::Imperial6 { (23u8, 72u8) } else { (28, 67) };
            for note in lo..=hi {
                for vel in [20u8, 80, 127] {
                    let mut b = BassSynth::new(kind, FS, 7);
                    b.note_on(note, vel);
                    let x = render(&mut b, 24_000);
                    assert!(x.iter().all(|v| v.is_finite() && v.abs() < 0.999), "{kind:?} {note} v{vel}: runaway");
                    let rms = (x[4800..].iter().map(|v| (v * v) as f64).sum::<f64>() / 19_200.0).sqrt();
                    assert!(rms > 1e-4, "{kind:?} {note} v{vel}: silent ({rms})");
                    let st = &b.strings[b.last_voice];
                    let fret = note as f64 - st.open_midi as f64;
                    let binh = b.model.b[st.idx] * 4f64.powf(fret / 12.0);
                    let sharp = if fret > 0.0 { b.model.stop_sharp } else { 0.0 };
                    let f_nom = 440.0 * ((note as f64 - 69.0) / 12.0).exp2();
                    let cents = 1200.0 * (f0_of(&x[4800..], f_nom, binh) / f_nom).log2() - sharp;
                    assert!(cents.abs() < 5.0, "{kind:?} {note} v{vel}: {cents:.1} cents");
                    let jump = x.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0f32, f32::max);
                    assert!(jump < 0.25, "{kind:?} {note} v{vel}: click {jump}");
                }
            }
        }
    }

    #[test]
    fn default_fingering_follows_the_left_hand() {
        let b = BassSynth::new(BassKind::JBass, FS, 1);
        // hand at the 5th fret: E1 open (nothing else), A1 on the E string, C3 and G3 on the G string
        assert_eq!(b.choose_string(28), (0, 0.0));
        assert_eq!(b.choose_string(33), (0, 5.0));
        assert_eq!(b.choose_string(48), (3, 5.0));
        assert_eq!(b.choose_string(55), (3, 12.0));
        let b6 = BassSynth::new(BassKind::Imperial6, FS, 1);
        assert_eq!(b6.choose_string(28), (0, 5.0));
        assert_eq!(b6.choose_string(55), (5, 7.0));
    }

    #[test]
    fn controls_round_trip_and_defaults_are_neutral() {
        for kind in KINDS {
            let mut a = BassSynth::new(kind, FS, 3);
            let mut b = BassSynth::new(kind, FS, 3);
            for c in b.controls() {
                let v = b.get_control(c.id).unwrap();
                assert!(b.set_control(c.id, v), "{}", c.id);
                assert!((b.get_control(c.id).unwrap() - v).abs() < 1e-9, "{}", c.id);
            }
            a.note_on(40, 100);
            b.note_on(40, 100);
            assert!(render(&mut a, 9600) == render(&mut b, 9600), "{kind:?}: set(get) changed the sound");
        }
    }

    #[test]
    fn wear_zero_is_identical_and_wear_is_deterministic() {
        for kind in KINDS {
            let go = |w: Option<Wear>| {
                let mut b = BassSynth::new(kind, FS, 5);
                if let Some(w) = w {
                    b.set_wear(w);
                }
                b.note_on(41, 110);
                render(&mut b, 14_400)
            };
            let mint = go(None);
            assert!(mint == go(Some(Wear::new(0.0, 4))), "{kind:?}");
            let worn = go(Some(Wear::new(0.8, 4)));
            assert!(worn != mint && worn == go(Some(Wear::new(0.8, 4))), "{kind:?}");
            assert!(worn != go(Some(Wear::new(0.8, 5))), "{kind:?}: seed ignored");
            assert!(worn.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn articulations_and_keyswitches() {
        let energy = |x: &[f32]| x.iter().map(|v| (v * v) as f64).sum::<f64>();
        let mut b = BassSynth::new(BassKind::PBass, FS, 2);
        b.note_on(33, 100);
        let open = render(&mut b, 24_000);
        // ghost keyswitch (MODO A#-1, an octave down here): a dead thump
        let mut g = BassSynth::new(BassKind::PBass, FS, 2);
        g.note_on(10, 100);
        g.note_on(33, 100);
        let dead = render(&mut g, 24_000);
        assert!(energy(&dead[9600..]) < 1e-3 * energy(&open[9600..]));
        // let ring holds the note after note-off
        let mut r = BassSynth::new(BassKind::PBass, FS, 2);
        r.control_change(64, 127);
        r.note_on(33, 100);
        r.note_off(33);
        let ring = render(&mut r, 24_000);
        b.note_off(33);
        let stopped = render(&mut b, 24_000);
        assert!(energy(&ring[12_000..]) > 100.0 * energy(&stopped[12_000..]));
        // legato slide (CC65) moves the sounding note without a new pluck
        let mut s = BassSynth::new(BassKind::Fretless, FS, 2);
        s.control_change(65, 127);
        s.note_on(28, 100);
        render(&mut s, 9600);
        s.note_on(33, 100);
        let x = render(&mut s, 48_000);
        let f = f0_of(&x[36_000..], 55.0, 0.0);
        assert!((1200.0 * (f / 55.0).log2()).abs() < 15.0, "slide landed at {f} Hz");
    }
}
