//! Didgeridoo: a coupled lip, vocal-tract and bore physical model.
//!
//! What is simulated, and nothing is painted on afterwards:
//! - **Bore.** The instrument is a real tube described by its radius along its length: mouthpiece
//!   (beeswax rim), taper, bell flare and the irregular termite-hollowed walls of a eucalyptus log.
//!   Its input impedance and its radiation transfer are computed from that geometry with lossy
//!   transmission matrices (visco-thermal wall losses, Levine-Schwinger style radiation load), then
//!   turned into a bank of resonance modes (peak frequency, Q and height found from the admittance
//!   around each peak; radiation weight from the transfer at the peak). The modes run as complex
//!   one-pole filters, so the bore answers the lips sample by sample, with its real inharmonic
//!   resonances (about 1 : 2.6 : 4.3 ...), not a harmonic delay line.
//! - **Lips.** An outward-striking valve (one mass, spring and damper per lip pair, with fleshy
//!   contact when they close) driven by the pressure difference across them. Flow through the slit
//!   follows Bernoulli and is solved exactly each sample against the impedance of everything in
//!   series with it (Fletcher 1993; Adachi and Sato 1996).
//! - **Vocal tract.** The player's mouth and throat sit upstream of the lips as a second impedance in
//!   series (Tarnopolsky, Fletcher, Hollenberg, Lange, Smith and Wolfe, Nature 2005; JASA 2006).
//!   Where the tract impedance peaks, the flow into the bore is choked and the radiated sound dips;
//!   the bands between become the moving formants. Jaw, tongue and cheeks move those peaks.
//! - **Voice.** Singing while playing adds a glottal source in the mouth; the nonlinear lips mix it
//!   with the drone, giving the sum and difference tones of a real didgeridoo howl. Growl roughens it.
//! - **Playing.** Breath pressure, diaphragm pulses, tongue stops, "wa" jaw sweeps, rolled-R trill,
//!   circular breathing (nasal sniff with a cheek push) and toots (lips retuned to the second bore
//!   resonance) all act on the physical inputs above. Rhythm patterns sequence them.
//! - **Room and finish.** Stage ambience, wear, and an optional acid drive and resonant filter.
//!
//! The model runs at twice the output rate and is decimated. Geometry changes are refitted in small
//! pieces across render calls so the audio thread never stalls.

use crate::dsp::{midi_to_hz, Decimator2x, Rng};
use crate::instrument::{ControlGroup, ControlSpec, PmsInstrument};
use crate::reverb::StageAmbience;
use crate::wear::{Wear, WearDomain};
use std::f64::consts::PI;

const RHO: f64 = 1.2;
const C_AIR: f64 = 343.0;
const MAXM: usize = 96;
/// Sections of the vocal-tract waveguide (one sample each at the 2x rate: 17 cm).
const NS: usize = 48;
const R_SUB: f64 = 0.25e6;
const SEGS: usize = 96;
const TICK: u32 = 32;
const FMAX: f64 = 9000.0;

const LIP_COMPLIANCE: f64 = 1.05e-6; // m of opening per Pa of pressure difference
const OUT_GAIN: f64 = 0.33;

// ───────────────────────── complex numbers
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct C { re: f64, im: f64 }
impl C {
    const ZERO: C = C { re: 0.0, im: 0.0 };
    #[inline] const fn new(re: f64, im: f64) -> C { C { re, im } }
    #[inline] fn add(self, o: C) -> C { C::new(self.re + o.re, self.im + o.im) }
    #[inline] fn sub(self, o: C) -> C { C::new(self.re - o.re, self.im - o.im) }
    #[inline] fn mul(self, o: C) -> C { C::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re) }
    #[inline] fn sc(self, k: f64) -> C { C::new(self.re * k, self.im * k) }
    #[inline] fn div(self, o: C) -> C { let d = o.re * o.re + o.im * o.im; C::new((self.re * o.re + self.im * o.im) / d, (self.im * o.re - self.re * o.im) / d) }
    #[inline] fn abs(self) -> f64 { self.re.hypot(self.im) }
    #[inline] fn j(self) -> C { C::new(-self.im, self.re) }
    fn cos(self) -> C { C::new(self.re.cos() * self.im.cosh(), -self.re.sin() * self.im.sinh()) }
    fn sin(self) -> C { C::new(self.re.sin() * self.im.cosh(), self.re.cos() * self.im.sinh()) }
}

// ───────────────────────── instrument types
/// The three didgeridoos in the catalogue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DidgeridooKind {
    /// Termite-hollowed eucalyptus yidaki: gently conical, rough bore, small bell.
    Yidaki,
    /// Short flared mago: smoother, strongly flared bell, brighter and louder upper resonances.
    Mago,
    /// The yidaki driven into an acid-style resonant filter.
    AcidDidge,
}

include!("didgeridoo_calls.rs");
include!("didgeridoo_hires.rs");

/// Rhythm patterns for the built-in sequencer: sixteen sixteenth-note steps each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BreathPattern { Steady, Pulse, Heartbeat, Gallop, Traditional, Huff, Bounce, WaWa, Vowels, Talking, Diddly, ThroatSong, Growl, Dingo, Kookaburra, TootBounce, Scoop, FastRun, Warble, Yips, Squeal, Whistle }
impl BreathPattern {
    pub const ALL: [BreathPattern; 22] = [Self::Steady, Self::Pulse, Self::Heartbeat, Self::Gallop, Self::Traditional, Self::Huff, Self::Bounce, Self::WaWa, Self::Vowels, Self::Talking, Self::Diddly, Self::ThroatSong, Self::Growl, Self::Dingo, Self::Kookaburra, Self::TootBounce, Self::Scoop, Self::FastRun, Self::Warble, Self::Yips, Self::Squeal, Self::Whistle];
    pub const NAMES: [&'static str; 22] = ["Steady", "Pulse", "Heartbeat", "Gallop", "Traditional", "Huff", "Bounce", "Wa-wa", "Vowels", "Talking", "Diddly", "Throat song", "Growl", "Dingo", "Kookaburra", "Toot bounce", "Scoop", "Fast run", "Warble", "Yips", "Squeal", "Whistle"];
    /// One character per sixteenth: . rest, A accent, H diaphragm huff, S tongue stop, D double tongue,
    /// W wa, E ee, O oo, R ah, N sniff (circular breath), Y yelp, L dingo howl, K kookaburra laugh,
    /// M hummed throat tone, U hummed tone an octave higher, G growl, T toot, B pitch scoop,
    /// and falsetto animal calls measured from field recordings: Y yip, L whoop, K chirp train,
    /// V warble, Q squeal, X whistle.
    fn steps(self) -> &'static [u8; 16] {
        match self {
            Self::Steady => b"................",
            Self::Pulse => b"A...A...A...A...",
            Self::Heartbeat => b"A.A.....A.A.....",
            Self::Gallop => b"H..SA.SAH..SA.SA",
            Self::Traditional => b"S.W.H.S.W.H.S.WN",
            Self::Huff => b"H...H.H.H...H.HN",
            Self::Bounce => b"A.W.A.N.A.W.A.H.",
            Self::WaWa => b"W...W...W...W.E.",
            Self::Vowels => b"O...E...R...E...",
            Self::Talking => b"W.E.S.Y.W.S.E.N.",
            Self::Diddly => b"DSDSDSDSA.DSDSN.",
            Self::ThroatSong => b"M...A...U.A.N...",
            Self::Growl => b"G...A.S.G...A.SN",
            Self::Dingo => b"L.......L.......",
            Self::Kookaburra => b"K.............N.",
            Self::TootBounce => b"A.S.T...A.S.T.N.",
            Self::Scoop => b"B...A.S.B...A.SN",
            Self::FastRun => b"SWSESWSESWSESRSN",
            Self::Warble => b"V...........A..N",
            Self::Yips => b"Y..Y..Y..A..Y.YN",
            Self::Squeal => b"Q.......Q.....N.",
            Self::Whistle => b"X...X...X...X..N",
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ev { Accent, Huff, Stop, Double, Wa, Ee, Oo, Ah, Sniff, Yelp, Howl, Kook, Hum, Growl, Toot, Scoop, Warble, Squeal, Whistle }
impl Ev {
    /// Which call-template family a falsetto call plays (see didgeridoo_calls.rs).
    fn call_kind(self) -> Option<u8> { match self { Ev::Warble => Some(0), Ev::Whistle => Some(1), Ev::Yelp => Some(2), Ev::Squeal => Some(3), Ev::Kook => Some(4), Ev::Howl => Some(5), _ => None } }
    fn from(c: u8) -> Option<(Ev, f64)> {
        Some(match c {
            b'A' => (Ev::Accent, 0.0), b'H' => (Ev::Huff, 0.0), b'S' => (Ev::Stop, 0.0), b'D' => (Ev::Double, 0.0),
            b'W' => (Ev::Wa, 0.0), b'E' => (Ev::Ee, 0.0), b'O' => (Ev::Oo, 0.0), b'R' => (Ev::Ah, 0.0), b'N' => (Ev::Sniff, 0.0),
            b'Y' => (Ev::Yelp, 0.0), b'L' => (Ev::Howl, 0.0), b'K' => (Ev::Kook, 0.0), b'M' => (Ev::Hum, 0.0), b'U' => (Ev::Hum, 5.0),
            b'G' => (Ev::Growl, 0.0), b'V' => (Ev::Warble, 0.0), b'Q' => (Ev::Squeal, 0.0), b'X' => (Ev::Whistle, 0.0), b'T' => (Ev::Toot, 0.0), b'B' => (Ev::Scoop, 0.0),
            _ => return None,
        })
    }
}

// ───────────────────────── controls
macro_rules! controls {
    ($( $i:ident $id:literal $name:literal $g:ident $cc:expr, $bip:literal $def:literal; )*) => {
        #[allow(non_camel_case_types, dead_code)] #[derive(Clone, Copy)] #[repr(usize)] enum K { $($i,)* N }
        static CONTROLS: &[ControlSpec] = &[ $( ControlSpec { id: $id, name: $name, group: ControlGroup::$g, cc: $cc, bipolar: $bip }, )* ];
        const DEFAULTS: [f64; K::N as usize] = [ $($def,)* ];
    };
}
controls! {
    EXPR "expression" "Breath pressure (CC 11)" Performance Some(11), false 0.7;
    VIBD "vibrato_depth" "Diaphragm pulse depth" Performance Some(1), false 0.0;
    VIBR "vibrato_rate" "Diaphragm pulse rate" Performance Some(76), false 0.45;
    PAT "breath_pattern" "Rhythm (22 patterns: steady, pulse, heartbeat, gallop, traditional, huff, bounce, wa-wa, vowels, talking, diddly, throat song, growl, dingo, kookaburra, toot bounce, scoop, fast run, warble, yips, squeal, whistle)" Performance Some(86), false 0.0;
    RATE "rhythm_rate" "Rhythm tempo (50-200 BPM)" Performance Some(87), false 0.45;
    RDEP "rhythm_depth" "Rhythm strength" Performance Some(88), false 0.6;
    ACC "accent" "Attack and accent strength" Performance Some(73), false 0.5;
    PORT "portamento" "Slide time between drones" Performance Some(5), false 0.3;
    TOOT "toot" "Toot: lips jump to the horn note" Performance Some(80), false 0.0;
    LIPT "lip_tension" "Lip tension" Excitation Some(14), true 0.5;
    LIPF "lip_firmness" "Lips pressed together" Excitation Some(15), false 0.5;
    LIPL "lip_looseness" "Loose, floppy lips" Excitation Some(17), false 0.5;
    BUZZ "buzz_noise" "Lip air turbulence" Excitation Some(18), false 0.3;
    TRILL "tongue_trill" "Rolled-R tongue trill" Excitation Some(19), false 0.0;
    VOICE "voice" "Voice: sing into the tube" Excitation Some(20), false 0.0;
    VPIT "voice_pitch" "Voice pitch (-12 to +24 semitones from the drone)" Excitation Some(21), false 0.528;
    GROWL "growl" "Throat growl" Excitation Some(22), false 0.0;
    FALS "falsetto" "Falsetto through the mouth" Excitation Some(12), false 0.0;
    FPIT "falsetto_pitch" "Falsetto and call pitch (250-1800 Hz; calls shift +-0.6 octave)" Excitation Some(13), false 0.5;
    JAW "jaw" "Jaw and vowel (oo to ah)" Resonator Some(23), false 0.35;
    TONG "tongue" "Tongue (back to front, oo to ee)" Resonator Some(24), false 0.4;
    TRACT "tract_strength" "Vocal tract coupling" Resonator Some(25), false 0.5;
    CHEEK "cheeks" "Puffed cheeks" Resonator Some(26), false 0.4;
    TAPER "taper" "Bore taper (cylinder to cone)" Mechanics Some(27), false 0.0;
    FLARE "flare" "Bell flare" Mechanics Some(28), false 0.0;
    BELL "bell_size" "Bell diameter" Mechanics Some(29), false 0.05;
    ROUGH "roughness" "Termite bore roughness" Mechanics Some(30), false 0.25;
    WALL "wall" "Wall (smooth PVC to soft old wood)" Mechanics Some(31), false 0.3;
    MOUTH "mouthpiece" "Beeswax mouthpiece diameter" Mechanics Some(9), false 0.6;
    WAIST "waist" "Narrow waist in the bore" Mechanics Some(3), false 0.6;
    SNIFF "sniff" "Circular-breathing inhale noise" Performance Some(85), false 0.4;
    HUMAN "humanize" "Humanize" Performance Some(89), false 0.35;
    ADRV "acid_drive" "Acid drive" Resonator Some(70), false 0.0;
    ACUT "acid_cutoff" "Acid cutoff" Resonator Some(74), false 0.6;
    ARES "acid_reso" "Acid resonance" Resonator Some(71), false 0.0;
    AENV "acid_env" "Acid envelope" Resonator Some(72), false 0.0;
    ROOM "room" "Room" Space Some(91), false 0.3;
    RECD "recorded" "Recorded character: 0 dry, 0.5 field yidaki recording, 1 phone-recorded call sessions" Space Some(92), false 0.5;
    RSIZE "room_size" "Room size" Space Some(90), false 0.5;
    DIST "distance" "Distance" Space None, false 0.3;
    ANG "angle" "Angle" Space None, true 0.5;
    SPRD "mic_spread" "Mic width" Space None, false 0.6;
    VOL "volume" "Volume" Performance Some(7), false 0.8;
}
const NC: usize = K::N as usize;
const GEO: [K; 7] = [K::TAPER, K::FLARE, K::BELL, K::ROUGH, K::WALL, K::MOUTH, K::WAIST];

/// Every control value, normalised 0..1, in the order of `controls()`.
#[derive(Clone, Copy, Debug)]
pub struct DidgeridooParams { pub values: [f64; NC] }
impl DidgeridooParams {
    pub fn for_kind(kind: DidgeridooKind) -> Self {
        let mut v = DEFAULTS;
        match kind {
            DidgeridooKind::Yidaki => {}
            DidgeridooKind::Mago => { v[K::TAPER as usize] = 0.7; v[K::FLARE as usize] = 0.75; v[K::BELL as usize] = 0.75; v[K::ROUGH as usize] = 0.25; v[K::WALL as usize] = 0.3; v[K::JAW as usize] = 0.45; }
            DidgeridooKind::AcidDidge => { v[K::RECD as usize] = 0.0; v[K::ADRV as usize] = 0.45; v[K::ACUT as usize] = 0.42; v[K::ARES as usize] = 0.6; v[K::AENV as usize] = 0.55; v[K::PAT as usize] = 1.0 / 21.0; v[K::RATE as usize] = 0.6; v[K::ROUGH as usize] = 0.4; v[K::ROOM as usize] = 0.22; }
        }
        Self { values: v }
    }
    pub fn get(&self, id: &str) -> Option<f64> { CONTROLS.iter().position(|c| c.id == id).map(|i| self.values[i]) }
    pub fn set(&mut self, id: &str, v: f64) -> bool { match CONTROLS.iter().position(|c| c.id == id) { Some(i) => { self.values[i] = v.clamp(0.0, 1.0); true } None => false } }
    #[inline] fn v(&self, k: K) -> f64 { self.values[k as usize] }
}
impl Default for DidgeridooParams { fn default() -> Self { Self::for_kind(DidgeridooKind::Yidaki) } }

// ───────────────────────── the tube
#[derive(Clone, Copy, PartialEq, Debug)]
struct Geometry { length: f64, r_mouth: f64, r_bell: f64, taper: f64, flare: f64, rough: f64, loss: f64, waist: f64, seed: u64 }
impl Geometry {
    fn from(p: &DidgeridooParams, w: &Wear, length: f64) -> Self {
        let loss = (0.8 + 2.2 * p.v(K::WALL).powf(1.3)) * (1.0 + 0.9 * w.level(WearDomain::Loss) + 0.6 * w.level(WearDomain::Structure));
        Self {
            length,
            r_mouth: 0.0105 + 0.0075 * p.v(K::MOUTH),
            r_bell: 0.018 + 0.055 * p.v(K::BELL),
            taper: p.v(K::TAPER),
            flare: p.v(K::FLARE),
            waist: p.v(K::WAIST),
            rough: (p.v(K::ROUGH) + 0.4 * w.level(WearDomain::Structure)).min(1.2),
            loss,
            seed: w.seed ^ 0x5eed_d1d6,
        }
    }
    fn radius(&self, u: f64) -> f64 {
        let p = 3.0 - 2.4 * self.taper;
        let rb = self.r_bell.max(self.r_mouth * 1.1);
        let mut r = self.r_mouth + (rb - self.r_mouth) * u.powf(p);
        let f = ((u - 0.68) / 0.32).max(0.0);
        r *= 1.0 + self.flare * 1.7 * f * f * f;
        // termites often leave the middle narrower than either end
        r *= 1.0 - 0.9 * self.waist * (PI * u.powf(0.8)).sin().powi(2);
        // the bore opens out just behind the wax rim
        let um = (0.06 / self.length).min(0.2);
        let t = (u / um).min(1.0);
        r += self.r_mouth * 0.28 * t * t * (3.0 - 2.0 * t);
        // termite tunnels: a few lumps, chambers and narrow knots, fixed for each individual log
        let mut h = self.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut rnd = || { h ^= h << 13; h ^= h >> 7; h ^= h << 17; (h >> 11) as f64 / (1u64 << 53) as f64 };
        let mut b = 0.0;
        for i in 0..9 {
            let (a, k, ph) = (rnd() - 0.5, 1.5 + i as f64 * 1.9 + rnd(), rnd() * 2.0 * PI);
            b += a * (2.0 * PI * k * u + ph).sin() / (1.0 + 0.15 * i as f64);
        }
        for _ in 0..3 {
            let (c, wdt, d) = (0.1 + 0.85 * rnd(), 0.015 + 0.03 * rnd(), rnd() * 0.9 - 0.55);
            b += d * (-((u - c) / wdt).powi(2)).exp();
        }
        (r * (1.0 + self.rough * 0.16 * b)).max(0.006)
    }
}

/// Resonances of one bore, found from its geometry.
#[derive(Clone, Debug)]
struct ModalSet { n: usize, f: [f64; MAXM], q: [f64; MAXM], r: [f64; MAXM], c: [C; MAXM], zd: f64, f1: f64 }

struct FitJob { g: Geometry, seg: Vec<(f64, f64)>, freqs: Vec<f64>, z: Vec<C>, t: Vec<C>, i: usize, m: Option<ModalSet>, mat: Vec<f64>, rhs: Vec<f64>, j: usize }
impl FitJob {
    fn new(g: Geometry) -> Self {
        let seg = (0..SEGS).map(|s| (g.length / SEGS as f64, g.radius((s as f64 + 0.5) / SEGS as f64))).collect();
        let mut freqs = Vec::with_capacity(1500);
        let mut f = 18.0;
        while f < FMAX { freqs.push(f); f += (f / 300.0).max(0.35); }
        let n = freqs.len();
        Self { g, seg, freqs, z: vec![C::ZERO; n], t: vec![C::ZERO; n], i: 0, m: None, mat: Vec::new(), rhs: Vec::new(), j: 0 }
    }
    fn eval(&self, f: f64) -> (C, C) {
        let w = 2.0 * PI * f;
        let a = self.g.radius(1.0);
        let zcb = RHO * C_AIR / (PI * a * a);
        let x = w * a / C_AIR;
        let zr = C::new(0.25 * x * x, 0.6133 * x).div(C::new(1.0 + 0.25 * x * x, 0.6133 * x)).sc(zcb);
        let (mut p, mut u) = (zr, C::new(1.0, 0.0));
        for &(l, r) in self.seg.iter().rev() {
            let zc = RHO * C_AIR / (PI * r * r);
            let al = 2.96e-5 * f.sqrt() / r * self.g.loss;
            let kl = C::new(w / C_AIR + al, -al).sc(l);
            let (cs, sn) = (kl.cos(), kl.sin());
            let np = cs.mul(p).add(sn.mul(u).sc(zc).j());
            let nu = sn.mul(p).sc(1.0 / zc).j().add(cs.mul(u));
            p = np; u = nu;
        }
        (p.div(u), C::new(0.0, w * RHO / (4.0 * PI)).div(u))
    }
    fn pole(f: f64, q: f64) -> C { let w = 2.0 * PI * f; C::new(-w / (2.0 * q), w * (1.0 - 1.0 / (4.0 * q * q)).max(0.01).sqrt()) }
    /// Basis responses of mode n at angular frequency w: the real and imaginary parts of its residue.
    fn basis(p: C, w: f64) -> (C, C) {
        let s = C::new(0.0, w);
        let a = C::new(1.0, 0.0).div(s.sub(p));
        let b = C::new(1.0, 0.0).div(s.sub(C::new(p.re, -p.im)));
        (a.add(b), a.sub(b).j())
    }
    /// Work through a slice of the job; returns the finished modes when everything is done.
    fn step(&mut self, budget: usize) -> Option<ModalSet> {
        if self.i < self.freqs.len() {
            let end = (self.i + budget).min(self.freqs.len());
            for k in self.i..end { let (z, t) = self.eval(self.freqs[k]); self.z[k] = z; self.t[k] = t; }
            self.i = end;
            return None;
        }
        if self.m.is_none() {
            let m = self.peaks();
            let n2 = 2 * m.n;
            self.mat = vec![0.0; n2 * n2]; self.rhs = vec![0.0; n2];
            self.m = Some(m);
            return None;
        }
        let m = self.m.as_ref().unwrap();
        let n2 = 2 * m.n;
        if self.j < self.freqs.len() {
            // least squares for the radiation residues, sharing the impedance's poles
            let end = (self.j + budget / 8 + 1).min(self.freqs.len());
            let poles: Vec<C> = (0..m.n).map(|n| Self::pole(m.f[n], m.q[n])).collect();
            let mut ph = vec![C::ZERO; n2];
            for k in self.j..end {
                let w = 2.0 * PI * self.freqs[k];
                let t = self.t[k];
                let wt = 1.0 / (t.re * t.re + t.im * t.im).max(1e-30);
                for n in 0..m.n { let (a, b) = Self::basis(poles[n], w); ph[2 * n] = a; ph[2 * n + 1] = b; }
                for r in 0..n2 {
                    let pr = ph[r];
                    self.rhs[r] += wt * (pr.re * t.re + pr.im * t.im);
                    let row = &mut self.mat[r * n2..r * n2 + n2];
                    for c in r..n2 { row[c] += wt * (pr.re * ph[c].re + pr.im * ph[c].im); }
                }
            }
            self.j = end;
            return None;
        }
        // solve (Cholesky with a whisper of ridge)
        let mut a = std::mem::take(&mut self.mat);
        let mut x = std::mem::take(&mut self.rhs);
        let tr: f64 = (0..n2).map(|i| a[i * n2 + i]).sum::<f64>() / n2.max(1) as f64;
        for r in 0..n2 { for c in 0..r { a[r * n2 + c] = a[c * n2 + r]; } a[r * n2 + r] += tr * 1e-7; }
        for c in 0..n2 {
            let mut d = a[c * n2 + c];
            for k in 0..c { d -= a[c * n2 + k] * a[c * n2 + k]; }
            let d = d.max(1e-300).sqrt();
            a[c * n2 + c] = d;
            for r in c + 1..n2 { let mut v = a[r * n2 + c]; for k in 0..c { v -= a[r * n2 + k] * a[c * n2 + k]; } a[r * n2 + c] = v / d; }
        }
        for r in 0..n2 { let mut v = x[r]; for k in 0..r { v -= a[r * n2 + k] * x[k]; } x[r] = v / a[r * n2 + r]; }
        for r in (0..n2).rev() { let mut v = x[r]; for k in r + 1..n2 { v -= a[k * n2 + r] * x[k]; } x[r] = v / a[r * n2 + r]; }
        let mut m = self.m.take().unwrap();
        for n in 0..m.n {
            let p = Self::pole(m.f[n], m.q[n]);
            let w = 2.0 * PI * m.f[n];
            let res = p.sc(m.r[n] * w / m.q[n]).div(C::new(0.0, 2.0 * p.im));
            let d = C::new(x[2 * n], x[2 * n + 1]);
            m.c[n] = if d.re.is_finite() && d.im.is_finite() { d.div(res) } else { C::ZERO };
        }
        Some(m)
    }
    fn peaks(&self) -> ModalSet {
        let (fq, z) = (&self.freqs, &self.z);
        let zc0 = RHO * C_AIR / (PI * self.g.r_mouth.powi(2));
        let mut m = ModalSet { n: 0, f: [0.0; MAXM], q: [0.0; MAXM], r: [0.0; MAXM], c: [C::ZERO; MAXM], zd: 0.0, f1: 0.0 };
        for i in 2..fq.len() - 2 {
            let a = z[i].abs();
            if !(a > z[i - 1].abs() && a >= z[i + 1].abs() && a > z[i - 2].abs() && a >= z[i + 2].abs() && a > 1.04 * zc0) || m.n == MAXM { continue; }
            // around a resonance the admittance is (1 + jQ(f/f0 - f0/f)) / R: a straight line in its imaginary part
            let (mut sx, mut sy, mut sxx, mut sxy, mut sre) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for k in i - 2..=i + 2 { let y = C::new(1.0, 0.0).div(z[k]); sx += fq[k]; sy += y.im; sxx += fq[k] * fq[k]; sxy += fq[k] * y.im; sre += y.re; }
            let beta = (5.0 * sxy - sx * sy) / (5.0 * sxx - sx * sx);
            let alpha = (sy - beta * sx) / 5.0;
            let f0 = if beta > 0.0 { (-alpha / beta).clamp(fq[i - 2], fq[i + 2]) } else { fq[i] };
            let rr = 5.0 / sre.max(1e-12);
            let q = (beta * rr * f0 / 2.0).clamp(2.0, 250.0);
            m.f[m.n] = f0; m.q[m.n] = q; m.r[m.n] = rr;
            m.n += 1;
        }
        m.f1 = if m.n > 0 { m.f[0] } else { C_AIR / (4.0 * self.g.length) };
        // the modes alone fall to zero between peaks; the real tube settles near its own wave impedance
        let mut d: Vec<f64> = fq.iter().zip(z).filter(|(f, _)| **f > 150.0).step_by(3).map(|(f, zz)| {
            let w = *f;
            let mut s = C::ZERO;
            for n in 0..m.n { s = s.add(C::new(m.r[n], 0.0).div(C::new(1.0, m.q[n] * (w / m.f[n] - m.f[n] / w)))); }
            zz.re - s.re
        }).collect();
        d.sort_by(|a, b| a.partial_cmp(b).unwrap());
        m.zd = d.get(d.len() / 2).copied().unwrap_or(0.0).clamp(0.0, zc0);
        m
    }
}

// ───────────────────────── a bank of resonances run as complex one-poles (trapezoidal, prewarped)
#[derive(Clone)]
struct Bank<const N: usize> { n: usize, a: [C; N], g: [C; N], c: [C; N], y: [C; N], h: [C; N], instant: f64 }
impl<const N: usize> Bank<N> {
    fn new() -> Self { Self { n: 0, a: [C::ZERO; N], g: [C::ZERO; N], c: [C::ZERO; N], y: [C::ZERO; N], h: [C::ZERO; N], instant: 0.0 } }
    /// Set mode i: peak height r (Pa s/m3) at f Hz with quality q.
    fn set(&mut self, i: usize, f: f64, q: f64, r: f64, c: C, fs: f64) {
        let t = 1.0 / fs;
        let w = 2.0 / t * (PI * f.min(fs * 0.45) / fs).tan();
        let s = (1.0 - 1.0 / (4.0 * q * q)).max(0.01).sqrt();
        let p = C::new(-w / (2.0 * q), w * s);
        let res = p.sc(r * w / q).div(C::new(0.0, 2.0 * p.im));
        let den = C::new(1.0, 0.0).sub(p.sc(t / 2.0));
        self.a[i] = C::new(1.0, 0.0).add(p.sc(t / 2.0)).div(den);
        self.g[i] = res.sc(t / 2.0).div(den);
        self.c[i] = c;
    }
    fn finish(&mut self, n: usize) {
        for i in n..self.n.max(n) { self.y[i] = C::ZERO; }
        self.n = n;
        self.instant = (0..n).map(|i| 2.0 * self.g[i].re).sum();
    }
    /// Pressure that is already decided before this sample's flow is known.
    #[inline] fn history(&mut self, u_prev: f64) -> f64 {
        let mut s = 0.0;
        for i in 0..self.n { let h = self.a[i].mul(self.y[i]).add(self.g[i].sc(u_prev)); self.h[i] = h; s += h.re; }
        2.0 * s
    }
    /// Commit this sample's flow; returns the weighted output (radiation).
    #[inline] fn commit(&mut self, u: f64) -> f64 {
        let mut o = 0.0;
        for i in 0..self.n { let y = self.h[i].add(self.g[i].sc(u)); self.y[i] = y; o += self.c[i].re * y.re - self.c[i].im * y.im; }
        2.0 * o
    }
    fn clear(&mut self) { self.y = [C::ZERO; N]; }
}

// ───────────────────────── small helpers
#[derive(Clone, Copy, Default)]
struct OnePole { z: f64, k: f64 }
impl OnePole {
    fn lp(fs: f64, hz: f64) -> Self { Self { z: 0.0, k: 1.0 - (-2.0 * PI * hz / fs).exp() } }
    #[inline] fn run(&mut self, x: f64) -> f64 { self.z += self.k * (x - self.z); self.z }
}
#[derive(Clone, Copy, Default)]
struct Band { lo: OnePole, hi: OnePole }
impl Band {
    fn new(fs: f64, a: f64, b: f64) -> Self { Self { lo: OnePole::lp(fs, a), hi: OnePole::lp(fs, b) } }
    #[inline] fn run(&mut self, x: f64) -> f64 { let h = self.hi.run(x); h - self.lo.run(h) }
}
#[inline] fn bump(t: f64, len: f64) -> f64 { if t > 0.0 && t < len { (PI * t / len).sin() } else { 0.0 } }

#[derive(Clone, Copy)]
struct Event { kind: Ev, t: f64, s: f64, x: f64 }

// ───────────────────────── the synth
pub struct DidgeridooSynth {
    fs: f64,
    fs2: f64,
    kind: DidgeridooKind,
    p: DidgeridooParams,
    wear: Wear,
    a4: f64,
    micro: [f64; 12],
    bend: f64,
    ev_bend: f64,
    call_hz: f64,
    call_t: f64,
    call_ev: f64,
    call_ha: [f64; 24],
    call_ng: [f64; 10],
    call_bp: [Biquad; 10],
    call_hn: usize,
    cal_sweep: Option<f64>,
    call_drive: Option<(f64, [f64; 20], [f64; 10])>,
    // the warble's measured call layer, played over the drone (hr_*)
    hr_idx: usize, hr_t: f64, hr_s: f64, hr_evt: f64, hr_over: bool, hr_ph: f64, hr_g: f64, hr_env: f64, hr_lip: f64,
    hr_hg: f64, hr_ng: f64, hr_j: usize, hr_a: [[f64; 16]; 2], hr_n: [[f64; 12]; 2], hr_f: [f64; 2], hr_bq: [[f64; 5]; 12], hr_z: [[f64; 4]; 12], hr_rng: Rng,
    // call voice style: how deeply the lips chop it (1 = fully) and how human it is (jitter, shimmer, free phases)
    cs_depth: f64, cs_human: f64, cs_rng: Rng, cs_jit: f64, cs_shim: f64, cs_rot: [(f64, f64); 24], cs_hf: f64, cs_rv: f64, cs_wenv: f64, cs_hfo: f64, cs_hfc: f64, cs_rt: f64, cs_gs: f64, cs_kind: usize, cs_kind_over: usize, bore_cdb: [f64; 20], bore_cdb_sc: f64, cs_hfbp: [Biquad; 2], rv_d: [Vec<f64>; 4], rv_i: [usize; 4], rv_lp: [f64; 4], rv_ap: [Vec<f64>; 2], rv_api: [usize; 2], cs_pull: f64, cs_last: f64,
    call_amp: f64,
    cjit: f64,
    breathy: f64,
    ev_glide: f64,
    ev_growl: f64,
    ev_semis: f64,
    bend_range: f64,
    pressure: f64,
    held: Vec<u8>,
    /// Performance keys (MIDI 60 and up): which are down, whether they started the drone themselves, next template per call kind.
    ks_held: Vec<u8>, ks_auto: bool, ks_next: [usize; 6],
    note: u8,
    gate: bool,
    vel: f64,
    // drone
    f_target: f64,
    f_now: f64,
    set: ModalSet,
    job: Option<FitJob>,
    geo_key: [f64; 7],
    scale_done: f64,
    bore: Bank<MAXM>,
    bore_nz: Bank<5>,
    u_turb_prev: f64,
    wood_warm: Biquad,
    wood_lp: OnePole,
    wg_f: [f64; NS],
    wg_b: [f64; NS],
    wg_r: [f64; NS],
    wg_z0: f64,
    wg_zl: f64,
    vowel: [Biquad; 4],
    // lips
    y: f64,
    v: f64,
    u: f64,
    dp: f64,
    lip_w2: f64,
    lip_d: f64,
    lip_y0: f64,
    lip_k: f64,
    // breath and gestures
    env: f64,
    env_to: f64,
    env_k: f64,
    p_lung: f64,
    events: Vec<Event>,
    clock: f64,
    step: usize,
    jaw: f64,
    tongue: f64,
    toot: f64,
    voice_amp: f64,
    sniff_amp: f64,
    gate_stop: f64,
    burst: f64,
    accent_env: f64,
    // voice and modulators
    vph: f64,
    vcycle: f64,
    vjit: f64,
    vib_ph: f64,
    trill_ph: f64,
    drift: [f64; 4],
    // signal path
    tick: u32,
    rng: Rng,
    breath_bp: Band,
    body_bp: [Band; 2],
    body_env: f64,
    body_rng: Rng,
    sniff_bp: Band,
    dc_x: f64,
    dc_y: f64,
    dec: [Decimator2x; 1],
    mic: MicEq,
    lp: [f64; 4],
    acid_k: f64,
    amb: StageAmbience,
    amb_key: [f64; 5],
    out_gain: f64,
    fph: f64,
    f_amp: f64,
    f_glide: f64,
    // the player's ear: the tube is chosen so the drone sits on the note
    trim: f64,
    y_mean: f64,
    y_hi: bool,
    period: f64,
    since: u32,
}

/// The same synth under its older name.
pub type DidgeridooVoice = DidgeridooSynth;

impl DidgeridooSynth {
    pub fn new(fs: f64, seed: u64) -> Self { Self::with_kind(DidgeridooKind::Yidaki, fs, seed) }

    pub fn with_kind(kind: DidgeridooKind, fs: f64, seed: u64) -> Self {
        let fs2 = fs * 2.0;
        let p = DidgeridooParams::for_kind(kind);
        let wear = Wear::new(0.0, seed);
        let mut s = Self {
            fs, fs2, kind, p, wear, a4: 440.0, micro: [0.0; 12], bend: 0.0, ev_bend: 0.0, call_hz: 0.0, call_t: 0.0, call_ev: 0.0, call_ha: [0.0; 24], call_ng: [0.0; 10], call_bp: { let mut b = [Biquad::new(); 10]; for (i, q) in b.iter_mut().enumerate() { q.band(150.0 * (5000.0f64 / 150.0).powf((i as f64 + 0.5) / 10.0), 2.5, fs * 2.0); } b }, call_hn: 0, cal_sweep: None, call_drive: None,
            hr_idx: usize::MAX, hr_t: 0.0, hr_s: 0.6, hr_evt: 0.0, hr_over: false, hr_ph: 0.0, hr_g: 0.0, hr_env: 0.0, hr_lip: 0.0,
            hr_hg: 1.0, hr_ng: 1.0, hr_j: usize::MAX, hr_a: [[0.0; 16]; 2], hr_n: [[0.0; 12]; 2], hr_f: [0.0; 2],
            hr_bq: { let mut q = [[0.0; 5]; 12]; for (b, c) in q.iter_mut().enumerate() { let w = 2.0 * PI * HIRES_NB[b] / fs; let al = w.sin() / (2.0 * 2.87); let a0 = 1.0 + al; *c = [al / a0, 0.0, -al / a0, -2.0 * w.cos() / a0, (1.0 - al) / a0]; } q },
            hr_z: [[0.0; 4]; 12], hr_rng: Rng::new(seed ^ 0x41e5),
            cs_depth: CALL_CHOP, cs_human: CALL_HUMAN, cs_rng: Rng::new(seed ^ 0xca11), cs_jit: 0.0, cs_shim: 0.0, cs_pull: CALL_PULL, cs_last: 0.0, cs_hf: CALL_HF, cs_rv: CALL_REVERB, cs_wenv: 0.0, cs_hfo: 0.0, cs_hfc: 1.0, cs_rt: CALL_RT, cs_gs: 0.0, cs_kind: 6, cs_kind_over: 6, bore_cdb: [0.0; 20], bore_cdb_sc: 0.0, cs_hfbp: { let mut a = Biquad::new(); a.band(6500.0, 1.2, fs * 2.0); let mut b = Biquad::new(); b.band(6500.0, 1.2, fs * 2.0); [a, b] },
            rv_d: [vec![0.0; 1931], vec![0.0; 2717], vec![0.0; 3613], vec![0.0; 4639]], rv_i: [0; 4], rv_lp: [0.0; 4],
            rv_ap: [vec![0.0; 509], vec![0.0; 773]], rv_api: [0; 2],
            cs_rot: { let mut r = Rng::new(0x5eed_ca11); let mut a = [(1.0, 0.0); 24]; for (k, x) in a.iter_mut().enumerate() { if k > 0 { let ph = 2.0 * PI * r.next_unipolar(); *x = (ph.cos(), ph.sin()); } } a }, call_amp: 0.0, cjit: 0.0, breathy: 0.0, ev_glide: 0.0, ev_growl: 0.0, ev_semis: 0.0, bend_range: 2.0, pressure: 0.0,
            held: Vec::with_capacity(16), ks_held: Vec::with_capacity(16), ks_auto: false, ks_next: [0; 6], note: 40, gate: false, vel: 0.8,
            f_target: 70.0, f_now: 70.0,
            set: ModalSet { n: 0, f: [0.0; MAXM], q: [0.0; MAXM], r: [0.0; MAXM], c: [C::ZERO; MAXM], zd: 0.0, f1: 70.0 },
            job: None, geo_key: [-1.0; 7], scale_done: 0.0,
            bore: Bank::new(), bore_nz: Bank::new(), u_turb_prev: 0.0, wood_warm: { let mut q = Biquad::new(); q.peak(360.0, 1.15, 6.2, fs2); q }, wood_lp: OnePole::lp(fs2, 2400.0), wg_f: [0.0; NS], wg_b: [0.0; NS], wg_r: [0.0; NS], wg_z0: 1e6, wg_zl: 1e6, vowel: [Biquad::new(); 4],
            y: 0.0, v: 0.0, u: 0.0, dp: 0.0, lip_w2: 0.0, lip_d: 0.0, lip_y0: 0.0, lip_k: 0.0,
            env: 0.0, env_to: 0.0, env_k: 0.01, p_lung: 0.0, events: Vec::with_capacity(16), clock: 0.0, step: 0,
            jaw: 0.35, tongue: 0.4, toot: 0.0, voice_amp: 0.0, sniff_amp: 0.0, gate_stop: 1.0, burst: 0.0, accent_env: 0.0,
            vph: 0.0, vcycle: 1.0, vjit: 0.0, vib_ph: 0.0, trill_ph: 0.0, drift: [0.0; 4],
            tick: 0, rng: Rng::new(seed ^ 0xd1d6),
            breath_bp: Band::new(fs2, 1400.0, 7000.0), body_bp: [Band::new(fs2, 70.0, 900.0), Band::new(fs2, 70.0, 900.0)], body_env: 0.0, body_rng: Rng::new(seed ^ 0xb0d1), sniff_bp: Band::new(fs2, 900.0, 4500.0),
            dc_x: 0.0, dc_y: 0.0, dec: [Decimator2x::new(fs2)], mic: MicEq::new(), lp: [0.0; 4], acid_k: 0.0,
            amb: StageAmbience::new(fs), amb_key: [-1.0; 5], out_gain: if kind == DidgeridooKind::Mago { OUT_GAIN * 0.25 } else { OUT_GAIN },
            fph: 0.0, f_amp: 0.0, f_glide: 0.0, trim: 0.86, y_mean: 0.0, y_hi: false, period: 0.0, since: 0,
        };
        // the instrument is fitted at full detail once, up front
        let g = Geometry::from(&s.p, &s.wear, s.ref_length());
        let mut j = FitJob::new(g);
        s.set = loop { if let Some(m) = j.step(1 << 20) { break m; } };
        s.geo_key = s.geo_now();
        s.f_now = s.set.f1;
        s.apply_scale(true);
        s
    }

    /// The bore's resonances as currently fitted: (Hz at the playing pitch, Q, peak impedance in Pa s/m3).
    pub fn resonances(&self) -> Vec<(f64, f64, f64)> { let sc = self.scale_done; (0..self.set.n).map(|i| (self.set.f[i] * sc, self.set.q[i], self.set.r[i])).collect() }
    /// Drive the call tone directly (pitch in Hz, amplitude 0..1.5), bypassing the rhythm calls.
    /// Calibration: a single unit sine at this pitch in place of any call.
    #[doc(hidden)] pub fn call_state(&self) -> (f64, f64, usize, usize) { (self.call_hz, self.call_amp, self.call_hn, self.events.len()) }
    /// Drive the call voice from a measured pitch, 20-band harmonic envelope and 10-band filler (dB), for calibration.
    #[doc(hidden)] pub fn call_style2(&mut self, hf: f64, reverb: f64) { self.cs_hf = hf; self.cs_rv = reverb.max(0.0); }
    #[doc(hidden)] pub fn call_rt(&mut self, rt: f64) { self.cs_rt = rt.clamp(0.1, 2.0); }
    #[doc(hidden)] pub fn call_kind_override(&mut self, k: usize) { self.cs_kind_over = k; }
    #[doc(hidden)] pub fn call_style(&mut self, chop: f64, human: f64, pull: f64) { self.cs_depth = chop.clamp(0.0, 1.0); self.cs_human = human.clamp(0.0, 1.0); self.cs_pull = pull.clamp(0.0, 2.0); }
    #[doc(hidden)] pub fn call_drive(&mut self, v: Option<(f64, [f64; 20], [f64; 10])>) { self.call_drive = v; }
    #[doc(hidden)] pub fn call_sweep(&mut self, hz: Option<f64>) { self.cal_sweep = hz; }
    #[doc(hidden)] pub fn probe(&self) -> (f64, f64, f64, f64) { (self.y, self.u, self.p_lung, self.dp) }
    pub fn kind(&self) -> DidgeridooKind { self.kind }
    pub fn params(&self) -> &DidgeridooParams { &self.p }
    pub fn params_mut(&mut self) -> &mut DidgeridooParams { &mut self.p }

    fn ref_length(&self) -> f64 { if self.kind == DidgeridooKind::Mago { 1.25 } else { 1.6 } }
    fn geo_now(&self) -> [f64; 7] { let mut k = GEO.map(|c| self.p.v(c)); k[4] += 10.0 * self.wear.level(WearDomain::Loss) + 100.0 * self.wear.level(WearDomain::Structure); k }

    fn note_hz(&self, n: u8) -> f64 {
        let cents = self.micro[(n % 12) as usize] + 18.0 * self.wear.part_gauss(7, 0x71) * self.wear.level(WearDomain::Tuning);
        midi_to_hz(n as f64 + (cents + 0.0) / 100.0) * self.a4 / 440.0
    }

    /// Lips play a touch above the bore's first resonance; this places the bore so the drone lands on the note.
    /// How loudly this bore passes a voice from the lips to the air, per call band (dB): the modal transfer of the
    /// bore, averaged over each band. Calls are calibrated on one bore (CALL_BORE_REF) and corrected by the difference.
    fn bore_call_db(&self, sc: f64) -> [f64; 20] {
        let m = &self.set; let mut out = [0.0; 20];
        for b in 0..20 {
            let fc = 150.0 * (5000.0f64 / 150.0).powf(b as f64 / 19.0);
            let mut acc = 0.0;
            for j in 0..9 {
                let f = fc * 2f64.powf((j as f64 - 4.0) / 8.0 * 0.093 * 2.0); let w = 2.0 * PI * f;
                let (mut hr, mut hi) = (0.0, 0.0);
                for i in 0..m.n {
                    let fi = m.f[i] * sc; if fi > 0.42 * self.fs2 { break; }
                    let wi = 2.0 * PI * fi; let q = m.q[i]; let r = m.r[i];
                    let sq = (1.0 - 1.0 / (4.0 * q * q)).max(0.01).sqrt();
                    let (pr, pi) = (-wi / (2.0 * q), wi * sq);
                    // res = p * (r*wi/q) / (j*2*pi)
                    let k = r * wi / q / (2.0 * pi); let (rr, ri) = (pr * 0.0 + pi * k, -pr * k);
                    let (cr, ci) = (m.c[i].re, m.c[i].im); let (zr, zi) = (cr * rr - ci * ri, cr * ri + ci * rr);
                    // 0.5 * ( z/(jw - p) + conj(z)/(jw - conj p) )
                    let (d1r, d1i) = (-pr, w - pi); let n1 = d1r * d1r + d1i * d1i;
                    let (d2r, d2i) = (-pr, w + pi); let n2 = d2r * d2r + d2i * d2i;
                    hr += 0.5 * ((zr * d1r + zi * d1i) / n1 + (zr * d2r - zi * d2i) / n2);
                    hi += 0.5 * ((zi * d1r - zr * d1i) / n1 + (-zi * d2r - zr * d2i) / n2);
                }
                acc += 10.0 * (hr * hr + hi * hi + 1e-30).log10();
            }
            out[b] = acc / 9.0;
        }
        out
    }
    #[doc(hidden)] pub fn bore_call_profile(&self) -> [f64; 20] { self.bore_call_db(self.scale_done) }

    fn apply_scale(&mut self, force: bool) {
        let sc = self.f_now * self.trim * 2f64.powf((self.bend + self.ev_bend) / 12.0) / self.set.f1;
        if !force && (sc / self.scale_done - 1.0).abs() < 2e-5 { return; }
        self.scale_done = sc;
        if self.bore_cdb_sc <= 0.0 || (sc / self.bore_cdb_sc - 1.0).abs() > 0.02 || force {
            // correction toward the calibration bore: shape only (level is shared with the drone), smoothed, at most 12 dB
            let cur = self.bore_call_db(sc); let mut d = [0.0; 20];
            for b in 0..20 { d[b] = CALL_BORE_REF[b] - cur[b]; }
            let mean = d[3..18].iter().sum::<f64>() / 15.0;
            for b in 0..20usize { let (l, r) = (d[b.saturating_sub(1)], d[(b + 1).min(19)]); self.bore_cdb[b] = ((l + 2.0 * d[b] + r) / 4.0 - mean).clamp(-12.0, 12.0); }
            self.bore_cdb_sc = sc;
        }
        let m = &self.set;
        let mut n = 0;
        for i in 0..m.n { let f = m.f[i] * sc; if f > 0.42 * self.fs2 { break; } self.bore.set(i, f, m.q[i], m.r[i], m.c[i], self.fs2); n += 1; }
        self.bore.finish(n);
        self.bore.instant += m.zd;
        // Passive bore-resonance bank for internal turbulent air excitation (mode 1 gently + modes 2..5: ~55-550 Hz)
        let mut nn = 0;
        for i in 0..m.n.min(5) {
            let f = m.f[i] * sc;
            if f > 0.42 * self.fs2 { break; }
            let scale = if i == 0 { 0.25 } else { 1.0 };
            self.bore_nz.set(nn, f, (m.q[i] * 0.45).clamp(2.2, 16.0), m.r[i] * scale, m.c[i], self.fs2);
            nn += 1;
        }
        self.bore_nz.finish(nn);
    }

    /// The drone a performance key starts when no drone key is held: the instrument's home note.
    fn home_note(&self) -> u8 { match self.kind { DidgeridooKind::Yidaki => 37, DidgeridooKind::Mago => 40, DidgeridooKind::AcidDidge => 36 } }

    /// Template index for a call of kind `kd`: `how` 0 = the next one in turn, 1 = a random one, 2 = the longest (the fullest take).
    fn call_template(&mut self, kd: u8, how: u8) -> f64 {
        let idx: Vec<usize> = CALLS.iter().enumerate().filter(|(_, c)| c.kind == kd).map(|(i, _)| i).collect();
        if idx.is_empty() { return 0.0; }
        let pick = match how {
            0 => { let k = &mut self.ks_next[kd as usize]; let p = *k % idx.len(); *k += 1; p }
            1 => ((self.rng.next_unipolar() * idx.len() as f64) as usize).min(idx.len() - 1),
            _ => (0..idx.len()).max_by_key(|&j| CALLS[idx[j]].hz.len()).unwrap_or(0),
        };
        idx[pick] as f64
    }

    /// Performance keys, MIDI 60 and up (see `KEYS_LO`): one-shot mouth gestures and the falsetto animal calls of the
    /// reference players, so a recording can be played back by hand over a held drone. Velocity sets how strong.
    /// C4 tongue accent · C#4 double tongue · D4 wa · D#4 huff · E4 ee · F4 oo · F#4 sniff · G4 ah · G#4 hum · A4 growl · A#4 scoop · B4 toot
    /// C5 warble · D5 whistle · E5 yips · F5 squeal · G5 kookaburra chirps · A5 dingo whoops (white keys: the takes in turn; black keys: a random take of the call to the left)
    /// C6 the whole warble of reference 1, as recorded · D6..A6 the fullest take of whistle, yips, squeal, chirps, whoops
    fn perform_key(&mut self, note: u8, vel: f64) {
        if self.held.is_empty() && !self.gate { self.ks_auto = true; let h = self.home_note(); self.start(h, 0.8); }
        self.ks_held.retain(|&n| n != note); if self.ks_held.len() < 16 { self.ks_held.push(note); }
        let s = (0.15 + 1.05 * vel).min(1.2); let k = note - KEYS_LO;
        const GESTURE: [Ev; 12] = [Ev::Accent, Ev::Double, Ev::Wa, Ev::Huff, Ev::Ee, Ev::Oo, Ev::Sniff, Ev::Ah, Ev::Hum, Ev::Growl, Ev::Scoop, Ev::Toot];
        const CALL: [(Ev, u8); 6] = [(Ev::Warble, 0), (Ev::Whistle, 1), (Ev::Yelp, 2), (Ev::Squeal, 3), (Ev::Kook, 4), (Ev::Howl, 5)];
        let white = |m: u8| -> Option<usize> { [0u8, 2, 4, 5, 7, 9].iter().position(|&w| w == m) };
        if k < 12 { return self.trigger(GESTURE[k as usize], s, 0.0); }
        let (oct, m) = ((k - 12) / 12, (k - 12) % 12);
        let (slot, how) = match white(m) { Some(i) => (i, if oct == 0 { 0 } else { 2 }), None => match white(m.saturating_sub(1)) { Some(i) => (i, 1), None => return } };
        if oct > 1 { return; }
        let (ev, kd) = CALL[slot];
        if oct == 1 && slot == 0 && USE_HIRES_WARBLE { self.events.retain(|v| v.kind.call_kind().is_none()); self.hires_play(0); self.hr_s = s; return; }
        let x = self.call_template(kd, how); self.events.retain(|v| v.kind.call_kind().is_none()); self.hr_over = false; self.trigger(ev, s, x);
    }

    fn trigger(&mut self, kind: Ev, s: f64, x: f64) { if self.events.len() < 16 { self.events.push(Event { kind, t: 0.0, s, x }); } }

    // ─── control rate: everything slow is decided here
    fn control(&mut self) {
        let dt = TICK as f64 / self.fs2;
        let p = self.p;
        let w = self.wear;

        // geometry: refit in pieces when the tube itself changes
        let gk = self.geo_now();
        if gk != self.geo_key && self.job.is_none() { self.geo_key = gk; self.job = Some(FitJob::new(Geometry::from(&p, &w, self.ref_length()))); }

        // drone slide
        let pt = 0.004 + 0.5 * p.v(K::PORT).powi(2);
        self.f_now *= (self.f_target / self.f_now).powf(1.0 - (-dt / pt).exp());
        self.apply_scale(false);

        // humanize: slow wander in breath, lips and mouth
        let h = p.v(K::HUMAN);
        for (i, d) in self.drift.iter_mut().enumerate() { *d += (self.rng.next_bipolar() * 0.9 - *d * 0.6) * dt * (1.5 + i as f64); }

        // rhythm sequencer: sixteenth notes, a little swing and push from humanize
        let np = BreathPattern::ALL.len();
        let pat = BreathPattern::ALL[((p.v(K::PAT) * (np - 1) as f64).round() as usize).min(np - 1)];
        if self.gate && pat != BreathPattern::Steady {
            let bpm = 50.0 + 150.0 * p.v(K::RATE);
            let swing = if self.step % 2 == 0 { 1.0 + 0.25 * h } else { 1.0 - 0.25 * h };
            self.clock += dt * bpm / 15.0 / swing;
            while self.clock >= 1.0 {
                self.clock -= 1.0;
                self.step = (self.step + 1) % 16;
                let sw = 0.75 + 0.5 * self.rng.next_unipolar() * h;
                if let Some((e, x)) = Ev::from(pat.steps()[self.step]) {
                    // every call comes out a little different: its pitch varies by about +-20 %
                    let x = match e.call_kind() { Some(kd) => {
                        let n = CALLS.iter().filter(|c| c.kind == kd).count();
                        let pick = ((self.rng.next_unipolar() * n as f64) as usize).min(n - 1);
                        self.events.retain(|v| v.kind.call_kind().is_none());
                        CALLS.iter().enumerate().filter(|(_, c)| c.kind == kd).nth(pick).map(|(i, _)| i as f64).unwrap_or(0.0)
                    } None => x };
                    self.trigger(e, p.v(K::RDEP) * sw * if self.step % 4 == 0 { 1.15 } else { 1.0 }, x);
                }
            }
        }

        // gestures
        let (mut pm, mut gate, mut jaw, mut tng, voice, mut toot, mut sniff, mut burst) = (1.0, 1.0f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (glide, mut hum, mut hum_x, mut growl, mut scoop, mut cheek, mut breathy, mut cw, mut chz) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let mut cenv = [0.0f64; 20];
        let mut cflo = [0.0f64; 10];
        let mut cgain = 0.0f64;
        let mut ckind = 6usize;
        let mut hires: Option<(usize, f64, f64)> = None;
        let stop = |t: f64, s: f64, gate: &mut f64, pm: &mut f64, burst: &mut f64, tng: &mut f64| {
            if t < 0.0 { return; }
            if t < 0.032 { *gate = gate.min(((0.004 - t) / 0.004).max(0.0) + ((t - 0.028) / 0.004).max(0.0)); }
            else { *pm += s * 0.55 * (-(t - 0.032) / 0.05).exp(); *burst += s * (-(t - 0.032) / 0.008).exp(); }
            *tng += s * 0.35 * bump(t, 0.07);
        };
        for e in self.events.iter_mut() {
            e.t += dt;
            let (t, s) = (e.t, e.s);
            match e.kind {
                Ev::Huff => { pm += s * 0.85 * (t / 0.025).min(1.0) * (-(t - 0.025).max(0.0) / 0.16).exp(); jaw += s * 0.25 * bump(t, 0.25); burst += s * 0.25 * (-t / 0.05).exp(); breathy += s * (t / 0.02).min(1.0) * (-(t - 0.02).max(0.0) / 0.14).exp(); }
                Ev::Double => { stop(t, s, &mut gate, &mut pm, &mut burst, &mut tng); stop(t - 0.075, s * 0.8, &mut gate, &mut pm, &mut burst, &mut tng); }
                Ev::Oo => { tng -= s * 0.45 * bump(t, 0.32); jaw -= s * 0.3 * bump(t, 0.32); cheek += s * 0.35 * bump(t, 0.32); }
                Ev::Ah => { jaw += s * 0.75 * bump(t, 0.36); tng -= s * 0.1 * bump(t, 0.36); }
                // falsetto animal calls: replayed from templates cut out of field recordings of players
                Ev::Warble if USE_HIRES_WARBLE => { hires = Some((1 + (e.x as usize) % 2, s, t)); }
                Ev::Yelp | Ev::Howl | Ev::Kook | Ev::Warble | Ev::Squeal | Ev::Whistle => {
                    ckind = e.kind.call_kind().map(|k| k as usize).unwrap_or(6);
                    pm += s / 0.6 * CALL_PUSH * (t / 0.05).min(1.0);
                    let tp = &CALLS[e.x as usize];
                    let fpos = t * 100.0; let k = fpos as usize;
                    if k + 1 < tp.hz.len() {
                        let fr = fpos - k as f64;
                        let (h0, h1) = (tp.hz[k] as f64, tp.hz[k + 1] as f64);
                        if h0 > 0.0 || h1 > 0.0 { cw = 1.0; chz = if h0 > 0.0 && h1 > 0.0 { h0 * (1.0 - fr) + h1 * fr } else { h0.max(h1) }; }
                        for b in 0..20 { cenv[b] = tp.env[k * 20 + b] as f64 * (1.0 - fr) + tp.env[(k + 1) * 20 + b] as f64 * fr; }
                        for b in 0..10 { cflo[b] = tp.flo[k * 10 + b] as f64 * (1.0 - fr) + tp.flo[(k + 1) * 10 + b] as f64 * fr; }
                        cgain = 20.0 * (s / 0.6).max(1e-3).log10() + PLAYED_CALL_DB;
                    }
                }
                Ev::Hum => { let b = (bump(t, 0.5) * 1.6).min(1.0); hum += s * b; hum_x += s * b * e.x; }
                Ev::Growl => { let b = bump(t, 0.42); hum += s * 0.7 * b; growl += s * b; jaw += s * 0.2 * b; }
                Ev::Scoop => scoop -= s * 1.1 * bump(t, 0.38),
                Ev::Accent => pm += s * 0.55 * (-t / 0.07).exp(),
                Ev::Stop => stop(t, s, &mut gate, &mut pm, &mut burst, &mut tng),
                Ev::Wa => { jaw += s * 0.6 * bump(t, 0.3); tng -= s * 0.25 * bump(t, 0.3); }
                Ev::Ee => tng += s * 0.55 * bump(t, 0.22),
                Ev::Sniff => {
                    pm -= s * 0.32 * bump(t, 0.26); sniff += s * bump(t, 0.26);
                    if t > 0.26 { pm += s * 0.45 * (-(t - 0.26) / 0.08).exp(); }
                }
                Ev::Toot => toot += s * bump(t, 0.34),
            }
        }
        self.events.retain(|e| match e.kind.call_kind() {
            Some(0) if USE_HIRES_WARBLE => e.t < HIRES[1 + (e.x as usize) % 2].f0.len() as f64 * HIRES_HOP / 48000.0,
            Some(_) => e.t * 100.0 < CALLS[e.x as usize].hz.len() as f64, None => e.t < 1.0 });
        match hires {
            Some((i, s, t)) => { if i != self.hr_idx || t < self.hr_evt { self.hr_idx = i; self.hr_t = 0.0; self.hr_j = usize::MAX; } self.hr_evt = t; self.hr_s = s; }
            None => if !self.hr_over { self.hr_idx = usize::MAX; },
        }
        // the call voice: harmonics of the call pitch, each sized from the recorded envelope at its
        // frequency minus this instrument's own response there (CALL_RESP, measured with a sweep)
        let fpit = p.v(K::FPIT);
        let fals = p.v(K::FALS);
        if let Some((h, e, fl)) = self.call_drive { cw = 1.0; chz = h; cenv = e; cflo = fl; cgain = 0.0; pm += CALL_PUSH; }
        if cw > 0.0 { let k = if self.cs_kind_over < 6 { self.cs_kind_over } else { ckind }; if k < 6 { cgain += CALL_LEVEL_KIND_DB[k]; } }
        let (hz, on) = if cw > 0.0 { (chz * 2f64.powf((fpit - 0.5) * 1.2), true) }
            else if fals > 0.0 { (250.0 * 2f64.powf(fpit * 2.85), true) } else { (0.0, false) };
        if cw <= 0.0 && on {
            // plain falsetto: a whistle whose envelope falls away above the voice pitch
            let b0 = band_pos(hz);
            for b in 0..20 { cenv[b] = (30.0 - 5.0 * (b as f64 - b0).abs()).max(0.0); }
            for b in 0..10 { cflo[b] = 4.0; }
            cgain = 20.0 * (fals / 0.5).max(1e-3).log10() + PLAYED_CALL_DB;
        }
        self.call_hz = hz;
        self.call_ev = if on { 1.0 } else { 0.0 };
        // the filler under the call: breath and roughness noise in ten bands, sized like the harmonics
        // the rough, breathy part of a falsetto call: noise shaped like the call's own harmonic envelope. In the recordings
        // only 3-6 % of a call's energy (0.5-4 kHz) sits on the voice's harmonics; the rest is this wash around them.
        let rec0 = p.v(K::RECD);
        for b in 0..10 {
            let fc = 150.0 * (5000.0f64 / 150.0).powf((b as f64 + 0.5) / 10.0);
            let pos = band_pos(fc); let (i0, fr) = (pos.floor() as usize, pos.fract()); let i1 = (i0 + 1).min(19);
            let e = cenv[i0] * (1.0 - fr) + cenv[i1] * fr;
            self.call_ng[b] = if on && cw > 0.0 && e >= 3.0 && CALL_DIFFUSE_DB > -90.0 {
                10f64.powf(((e - (CALL_RESP[i0] * (1.0 - fr) + CALL_RESP[i1] * fr) + cgain + MicEq::call_corr(fc, rec0) + CALL_DIFFUSE_DB + if self.cs_kind < 6 { CALL_DIFFUSE_KIND_DB[self.cs_kind] } else { 0.0 } + self.bore_cdb[i0] * (1.0 - fr) + self.bore_cdb[i1] * fr).min(80.0)) / 20.0)
            } else { 0.0 };
        }
        if let Some(sw) = self.cal_sweep { self.call_hz = sw; self.call_ev = 1.0; }
        self.call_hn = 0;
        let rec = p.v(K::RECD);
        self.cs_kind = if self.cs_kind_over < 6 { self.cs_kind_over } else { ckind };
        self.cs_hfc = 10f64.powf((MicEq::call_corr(6500.0, rec) + if self.cs_kind < 6 { CALL_HF_KIND_DB[self.cs_kind] } else { 0.0 }) / 20.0);
        if on || self.cal_sweep.is_some() {
            let fmax = if self.cs_hf > 0.0 { 9500.0 } else { 5200.0 };
            for k in 1..=24 {
                let f = self.call_hz * k as f64;
                if f > fmax || f > self.fs * 0.45 || (self.cs_hf <= 0.0 && k > 16) { break; }
                let pos = band_pos(f);
                let (i0, fr) = (pos.floor() as usize, pos.fract()); let i1 = (i0 + 1).min(19);
                let db = if self.cal_sweep.is_some() { if k == 1 { 0.0 } else { -200.0 } } else {
                    let e = cenv[i0] * (1.0 - fr) + cenv[i1] * fr;
                    // above the templates' top band (5 kHz) the voice's partials keep falling, as recorded (CALL_HF_SLOPE per octave)
                    let bcorr = self.bore_cdb[i0] * (1.0 - fr) + self.bore_cdb[i1] * fr;
                    let hf = bcorr + if self.cs_kind < 6 { CALL_HARM_KIND_DB[self.cs_kind] + if f > 1800.0 && f < 4200.0 { CALL_MID_KIND_DB[self.cs_kind] } else { 0.0 } } else { 0.0 } + if f > 5000.0 { CALL_HF_SLOPE * (f / 5000.0).log2() + if self.cs_kind < 6 { CALL_HF_KIND_DB[self.cs_kind] } else { 0.0 } } else { 0.0 };
                    if e < 3.0 { -200.0 } else { e - (CALL_RESP[i0] * (1.0 - fr) + CALL_RESP[i1] * fr) + cgain + MicEq::call_corr(f, rec) + hf }
                };
                self.call_ha[k - 1] = 10f64.powf(db.min(80.0) / 20.0);
                self.call_hn = k;
            }
        }
        // callers shape a bright, ee-like mouth while calling
        // (no tongue push: an "ee" mouth put a 1.6 kHz peak in the calls that the recordings do not have)
        tng += CALL_TONGUE * f64::min(cw, 1.0); jaw += 0.25 * CALL_TONGUE * f64::min(cw, 1.0);
        self.breathy += (breathy - self.breathy) * (1.0 - (-dt / 0.01).exp()); self.ev_glide = glide; self.ev_growl = growl.min(1.0); self.ev_semis = if hum > 1e-3 { hum_x / hum } else { self.ev_semis }; self.ev_bend += (scoop - self.ev_bend) * (1.0 - (-dt / 0.02).exp());
        let k = 1.0 - (-dt / 0.012).exp();
        self.gate_stop = gate; self.burst = burst;
        self.sniff_amp += (sniff * (0.15 + p.v(K::SNIFF)) - self.sniff_amp) * k;

        // tongue trill and diaphragm pulses
        self.trill_ph = (self.trill_ph + dt * 27.0) % 1.0;
        let tr = p.v(K::TRILL) * (2.0 * PI * self.trill_ph).sin();
        self.vib_ph = (self.vib_ph + dt * (1.5 + 7.5 * p.v(K::VIBR))) % 1.0;
        pm += p.v(K::VIBD) * 0.4 * (2.0 * PI * self.vib_ph).sin() + tr * 0.22 + h * 0.06 * self.drift[0];
        self.accent_env = (self.accent_env * (-dt / 0.12).exp()).max(pm - 1.0);

        // breath: attack and release
        self.env += (self.env_to - self.env) * (1.0 - (-dt / self.env_k).exp());
        let expr = (p.v(K::EXPR) + 0.35 * self.pressure).min(1.0);
        let lung = (400.0 + 3600.0 * expr.powf(1.3)) * self.env * pm.max(0.0) * self.gate_stop;
        self.p_lung += (lung - self.p_lung) * (1.0 - (-dt / 0.003).exp());

        // lips: tension sets their natural frequency relative to the bore's first and second resonances
        let f1 = self.f_now * self.trim * 2f64.powf((self.bend + self.ev_bend) / 12.0);
        let f2r = if self.set.n > 1 { self.set.f[1] / self.set.f[0] } else { 2.6 };
        self.toot += ((p.v(K::TOOT) + toot).min(1.0) - self.toot) * (1.0 - (-dt / 0.03).exp());
        let ten = 2f64.powf((p.v(K::LIPT) - 0.5) * 0.45 + h * 0.012 * self.drift[1]);
        let fl = f1 * (0.66 * ten).min(0.97) * (1.0 + self.toot.powf(1.5) * (f2r - 1.0));
        let wl = 2.0 * PI * fl;
        let ql = 2.0 * (1.5 + 7.0 * (1.0 - p.v(K::LIPL)).powi(2)) + 2.0 * w.level(WearDomain::Exciter);
        self.lip_w2 = wl * wl;
        self.lip_d = wl / ql;
        self.lip_k = LIP_COMPLIANCE * wl * wl;
        self.lip_y0 = (-2.25 - 0.75 * p.v(K::LIPF)) * 1e-3 - 0.3e-3 * self.toot;

        // vocal tract: four resonances behind the lips
        let jt = (p.v(K::JAW) + jaw + tr * 0.1 + h * 0.05 * self.drift[2]).clamp(0.0, 1.0);
        let tt = (p.v(K::TONG) + tng + tr * 0.25 + h * 0.05 * self.drift[3]).clamp(0.0, 1.0);
        let ks = 1.0 - (-dt / 0.018).exp();
        self.jaw += (jt - self.jaw) * ks; self.tongue += (tt - self.tongue) * ks;
        // the tract as a tube from the vocal folds (x = 0) to the lips (x = 1): larynx, pharynx,
        // a tongue constriction that slides from the throat (oo) to the palate (ee), the jaw opening
        // the front cavity (ah), and puffed cheeks as a wide reservoir behind the lips
        let ts = p.v(K::TRACT);
        let ch = (p.v(K::CHEEK) + cheek).clamp(0.0, 1.0);
        let gs = |x: f64, c: f64, w: f64| (-((x - c) / w).powi(2)).exp();
        let mut ar = [0.0; NS];
        for (i, a) in ar.iter_mut().enumerate() {
            let x = (i as f64 + 0.5) / NS as f64;
            let mut v = 3.0 * (1.0 - 0.55 * gs(x, 0.04, 0.07));
            v *= 1.0 + 1.6 * self.jaw * gs(x, 0.8, 0.2);
            v *= 1.0 - 0.5 * self.jaw * gs(x, 0.25, 0.1);
            v *= 1.0 - (0.55 + 0.35 * ts) * gs(x, 0.3 + 0.45 * self.tongue, 0.09);
            v += 8.0 * ch * gs(x, 0.86, 0.08);
            *a = (v * (1.8 - 1.2 * ts)).max(0.12) * 1e-4;
        }
        for j in 0..NS - 1 { self.wg_r[j] = (ar[j] - ar[j + 1]) / (ar[j] + ar[j + 1]); }
        // vowel formants (tongue t: back to front, jaw j: closed to open): an ee formant that rises
        // with the tongue, its upper partner, an open-jaw ah band, and the dark oo shelf
        let (t, jw) = (self.tongue, self.jaw);
        let d = (ts / 0.5).min(2.0);
        self.vowel[0].peak(1250.0 + 500.0 * t, 4.5, d * 18.0 * t * (1.0 - 0.5 * jw), self.fs2);
        self.vowel[1].peak(2300.0 + 400.0 * t, 5.0, d * 5.0 * t, self.fs2);
        self.vowel[2].peak(900.0 + 300.0 * jw, 2.5, d * 8.0 * jw * (1.0 - t), self.fs2);
        self.vowel[3].shelf(1200.0, -d * 9.0 * (1.0 - t) * (1.0 - 0.5 * jw), self.fs2);
        self.wg_z0 = RHO * C_AIR / ar[0];
        self.wg_zl = RHO * C_AIR / ar[NS - 1];

        // voice
        let va = (p.v(K::VOICE) + 0.7 * (p.v(K::GROWL) + self.ev_growl).min(1.0) + hum).min(1.4);
        self.call_t = (p.v(K::FALS) + voice).min(1.5);
        self.f_amp = 0.0;
        self.f_glide = self.ev_glide;
        self.voice_amp += (va - self.voice_amp) * (1.0 - (-dt / 0.04).exp());

        // acid filter
        let cut = 70.0 * 2f64.powf(p.v(K::ACUT) * 7.5 + p.v(K::AENV) * 4.0 * self.accent_env.min(1.5));
        self.acid_k = 1.0 - (-2.0 * PI * cut.min(self.fs * 0.4) / self.fs).exp();

        // space
        let ak = [p.v(K::ROOM), p.v(K::RSIZE), p.v(K::DIST), p.v(K::ANG), p.v(K::SPRD)];
        if ak != self.amb_key {
            self.amb_key = ak;
            self.amb.amount = ak[0]; self.amb.room_size = 0.3 + 1.2 * ak[1]; self.amb.damping = 0.55; self.amb.source_angle = ak[3] * 2.0 - 1.0; self.amb.source_distance = ak[2]; self.amb.mic_spread = ak[4];
            self.amb.update();
        }
    }

    // ─── one sample at twice the output rate
    #[inline]
    fn tick2(&mut self) -> f64 {
        if self.tick == 0 { self.control(); }
        self.tick = (self.tick + 1) % TICK;
        let p = &self.p;

        // vocal folds: a second valve. Wide open while just droning; for throat voice they slap shut
        // once per cycle, for falsetto they only flutter, growl roughens alternate cycles
        let vmix = self.voice_amp.min(1.2);
        let fmix = self.f_amp.min(1.2);
        let shut = (2.5 * vmix.max(fmix)).min(1.0);
        let mut ag = 1.5e-4 * (1.0 - shut).powi(2);
        if self.voice_amp > 1e-4 {
            let semis = -12.0 + 36.0 * p.v(K::VPIT) + self.ev_semis;
            let gr = (p.v(K::GROWL) + self.ev_growl).min(1.0);
            let fv = self.f_now * 2f64.powf(semis / 12.0) * (1.0 + gr * 0.03 * self.vjit);
            self.vph += fv / self.fs2;
            if self.vph >= 1.0 { self.vph -= 1.0; self.vjit = self.rng.next_bipolar(); self.vcycle = if self.vcycle > 0.9 { 1.0 - gr * 0.6 } else { 1.0 }; }
            let ph = self.vph;
            let g = if ph < 0.4 { 0.5 * (1.0 - (PI * ph / 0.4).cos()) } else if ph < 0.6 { (PI * (ph - 0.4) / 0.4).cos() } else { 0.0 };
            ag += vmix.min(1.0) * 0.8e-4 * g * self.vcycle * (1.0 + 0.35 * gr * self.vjit);
        }

        // flow through the folds into the tract (lungs behind them through the bronchi)
        let pin_g = self.wg_b[0];
        let ug = valve(ag * (2.0 / RHO).sqrt(), self.wg_z0 + R_SUB, self.p_lung * (1.0 + shut) - 2.0 * pin_g);
        let out_g = pin_g + self.wg_z0 * ug;

        // flow through the lips, solved exactly against the tract wave arriving at them and the bore
        // the singing voice also pushes on the lips from the mouth side (last sample's voice flow as pressure)
        let pin_l = self.wg_f[NS - 1] + self.cs_pull * self.wg_zl * self.cs_last;
        let hb = self.bore.history(self.u);
        let a = (self.bore.instant + self.wg_zl).max(1e3);
        let q = 2.0 * pin_l - hb;
        // the mouthpiece rim limits how far the lip slit can open
        const YS: f64 = 1.0e-3;
        let ap = YS * (self.y.max(0.0) / YS).tanh();
        let mut u = valve(0.018 * ap * (2.0 / RHO).sqrt(), a, q);
        // turbulence at the lip slit, bypass leak at the corners, and internal bore-resonated air turbulence
        let nz = self.rng.next_bipolar();
        let rec = p.v(K::RECD);
        let rec_scale = if rec <= 0.5 { 0.40 + 0.50 * rec } else { 0.65 + 1.10 * (rec - 0.5) };
        let b_nz = {
            let b0 = self.body_bp[0].run(self.body_rng.next_bipolar());
            self.body_bp[1].run(b0)
        };
        let u_turb = b_nz * (self.u.abs() + self.body_env * 2.5e-3) * 1.35 * (0.45 + 0.55 * p.v(K::BUZZ)) * rec_scale;
        u += u.abs() * nz * 0.055 * p.v(K::BUZZ) + self.burst * 2e-4 * nz;
        // falsetto and animal calls: a strong, nearly pure whistle tone of the voice, carried on the
        // lip flow into the tube and only lightly modulated as the lips open and close. Measured in
        // field recordings: 24-28 dB over the drone in its band, odd overtones, one pair of drone sidebands.
        self.call_amp += (self.call_ev - self.call_amp) * 0.004;
        self.cs_last = 0.0;
        if self.call_amp > 1e-4 && (self.call_hn > 0 || self.call_ng.iter().any(|g| *g > 0.0)) {
            self.cjit += self.rng.next_bipolar() * 2e-5 - self.cjit * 2e-4;
            self.fph = (self.fph + (self.call_hz * (1.0 + self.cjit + self.cs_human * self.cs_jit)).min(self.fs2 * 0.2) / self.fs2) % 1.0;
            let (s1, c1) = (2.0 * PI * self.fph).sin_cos();
            let (mut sk, mut ck, mut w) = (s1, c1, 0.0);
            // a human voice: small cycle-to-cycle pitch jitter (~0.8 %), level shimmer (~1 dB), harmonics not phase-locked
            let hu = self.cs_human;
            if hu > 0.0 {
                self.cs_jit += self.cs_rng.next_bipolar() * 4.5e-4 - self.cs_jit * 5.2e-4;
                self.cs_shim += self.cs_rng.next_bipolar() * 5.5e-3 - self.cs_shim * 3.5e-4;
            }
            for k in 0..self.call_hn {
                let (rc, rs) = self.cs_rot[k]; let (rc, rs) = (1.0 + hu * (rc - 1.0), hu * rs);
                w += self.call_ha[k] * (sk * rc + ck * rs);
                let ns = sk * c1 + ck * s1; ck = ck * c1 - sk * s1; sk = ns;
            }
            w *= 1.0 + hu * CALL_SHIMMER * self.cs_shim;
            // the voice rings in the mouth and tube before the lips chop it: a short dense reverb (two allpasses into a
            // four-line feedback network, ~0.35 s, darkening), mixed in so its tail fills between the partials
            if self.cs_rv > 0.0 {
                let mut x = w;
                for (j, g) in [(0usize, 0.6f64), (1, 0.55)] {
                    let buf = &mut self.rv_ap[j]; let i = self.rv_api[j]; let d = buf[i]; let v = x + g * d; buf[i] = v; x = d - g * v; self.rv_api[j] = (i + 1) % buf.len();
                }
                let o: [f64; 4] = [0, 1, 2, 3].map(|k| self.rv_d[k][self.rv_i[k]]);
                let h = [o[0] + o[1] + o[2] + o[3], o[0] - o[1] + o[2] - o[3], o[0] + o[1] - o[2] - o[3], o[0] - o[1] - o[2] + o[3]];
                for k in 0..4 {
                    let len = self.rv_d[k].len() as f64; let g = 10f64.powf(-3.0 * len / (self.cs_rt * self.fs2));
                    self.rv_lp[k] += 0.45 * (h[k] * 0.5 * g - self.rv_lp[k]);
                    let i = self.rv_i[k]; self.rv_d[k][i] = x * 0.5 + self.rv_lp[k]; self.rv_i[k] = (i + 1) % self.rv_d[k].len();
                }
                w = w + self.cs_rv * 2.0 * (o[0] + o[1] + o[2] + o[3]) * 0.25;
                w *= CALL_STYLE_TRIM;
            }
            // breath above the voice's partials (5-9 kHz), following the voice's level: recorded calls keep about -24 dB there
            self.cs_hfo = 0.0;
            if self.cs_hf > 0.0 {
                self.cs_wenv += (w.abs() - self.cs_wenv) * 0.002;
                let n0 = self.cs_rng.next_bipolar(); let n1 = self.cs_hfbp[0].run(n0); let n2 = self.cs_hfbp[1].run(n1);
                self.cs_hfo = n2 * self.cs_wenv * self.cs_hf * self.call_amp * 1.0e-5 * self.cs_hfc;
            }
            // the voice only gets through while the lips are open, so the drone chops it into a comb
            let chop = if self.cs_kind < 6 { CALL_CHOP_KIND[self.cs_kind] } else { self.cs_depth };
            self.cs_gs += (ap / YS - self.cs_gs) * CALL_GATE_SMOOTH;
            let gate = 1.0 - chop + chop * self.cs_gs;
            let wn = self.rng.next_bipolar();
            let mut fill = 0.0;
            for b in 0..10 { if self.call_ng[b] > 0.0 { fill += self.call_ng[b] * self.call_bp[b].run(wn); } }
            // breath pulses with the voice's own cycles, so the wash still sounds sung
            fill *= 0.55 + 0.45 * (2.0 * PI * self.fph).cos();
            let v = self.call_amp * 1.0e-5 * (w + fill) * gate; u += v; self.cs_last = v;
        }
        let mut rad = self.bore.commit(u);
        // Turbulent air column ringing the bore's real 2nd..6th resonances (fills the ~300 Hz dip naturally)
        let _ = self.bore_nz.history(self.u_turb_prev);
        let rad_nz = self.bore_nz.commit(u_turb);
        self.u_turb_prev = u_turb;
        rad = self.wood_lp.run(self.wood_warm.run(rad + rad_nz));
        // vowels: the mouth's formants on the radiated sound, sized to recorded high/low tongue playing
        for q in self.vowel.iter_mut() { rad = q.run(rad); }
        let pm = 2.0 * pin_l - self.wg_zl * u;
        let pb = 2.0 * self.bore.y[..self.bore.n].iter().map(|y| y.re).sum::<f64>() + self.set.zd * u;
        self.dp = pm - pb;

        // the tract waveguide moves one step (Kelly-Lochbaum junctions, a little wall loss)
        let (f, b) = (&self.wg_f, &self.wg_b);
        let mut nf = [0.0; NS];
        let mut nb = [0.0; NS];
        nf[0] = out_g;
        nb[NS - 1] = pm - pin_l;
        for k in 0..NS - 1 { let r = self.wg_r[k]; nf[k + 1] = (1.0 + r) * f[k] - r * b[k + 1]; nb[k] = r * f[k] + (1.0 - r) * b[k + 1]; }
        let wl = 0.9997;
        for k in 0..NS { nf[k] *= wl; nb[k] *= wl; }
        self.wg_f = nf;
        self.wg_b = nb;
        self.u = u;

        // lips: outward-striking mass on a spring, with soft contact when they close
        let x = self.y - self.lip_y0;
        let mut acc = -self.lip_w2 * x - self.lip_d * self.v + self.lip_k * self.dp;
        if self.y < 0.0 { acc += -self.lip_w2 * 0.2 * self.y - self.lip_d * 3.0 * self.v; }
        let t = 1.0 / self.fs2;
        self.v += acc * t;
        self.y += self.v * t;
        self.y = self.y.clamp(-6e-3, 12e-3);
        self.y_mean += (self.y - self.y_mean) * 0.0004;
        self.since += 1;
        let up = self.y > self.y_mean + 5e-5;
        if up && !self.y_hi {
            let per = self.since as f64;
            self.since = 0;
            if per > self.fs2 / 400.0 && per < self.fs2 / 15.0 {
                self.period = if self.period == 0.0 { per } else { self.period + (per - self.period) * 0.35 };
                if self.gate && self.toot < 0.12 && self.gate_stop > 0.99 && self.env > 0.5 {
                    let want = self.f_now * 2f64.powf((self.p.v(K::LIPT) - 0.5) * 1.2 / 12.0 + (self.bend + self.ev_bend) / 12.0);
                    let e = (want * self.period / self.fs2).ln();
                    if e.abs() < 0.25 { self.trim = (self.trim * (e * 0.06).exp()).clamp(0.6, 1.25); }
                }
            }
        } else if !up && self.y < self.y_mean - 5e-5 { self.y_hi = false; }
        if up { self.y_hi = true; }

        // what reaches the microphone: the bell, plus air at the lip corners and the nose
        let breath = self.breath_bp.run(nz) * (self.p_lung.max(0.0) / 4000.0).sqrt() * 0.0022 * (0.3 + p.v(K::BUZZ)) * (1.0 + 7.0 * self.breathy);
        let sniff = self.sniff_bp.run(self.rng.next_bipolar()) * self.sniff_amp * 0.05;
        // residual room/body floor (reduced now that the main low-mid turbulence rings inside the bore)
        let dry = rad * self.out_gain * (55.0 / self.f_now).powf(0.35);
        self.body_env += (dry.abs() - self.body_env) * (60.0 / self.fs2);
        let body = b_nz * self.body_env * BODY_GAIN * 0.48
            * { if rec <= 0.5 { 0.15 + 0.3 * rec } else { 0.3 + 1.4 * (rec - 0.5) } };
        // the call's breath above 5 kHz leaves the mouth directly, not only through the dark tube
        dry + breath + sniff + body + self.cs_hfo * CALL_HF_NOISE
    }

    fn hires_frame(&mut self, slot: usize, j: usize) {
        let tp = &HIRES[self.hr_idx];
        self.hr_f[slot] = tp.f0[j] as f64 / 4.0;
        for k in 0..16 { let v = tp.amp[j * 16 + k] as f64; self.hr_a[slot][k] = if v > 0.0 { 10f64.powf((v - 100.0) / 20.0) } else { 0.0 }; }
        for b in 0..12 { let v = tp.nz[j * 12 + b] as f64; self.hr_n[slot][b] = if v > 0.0 { 10f64.powf((v - 100.0) / 20.0) * HIRES_NORM[b] } else { 0.0 }; }
    }

    /// One output sample of the warble's measured call layer, relative to the drone's rms; pulsed by the lips.
    fn hires_tick(&mut self) -> f64 {
        let active = self.hr_idx < HIRES.len();
        self.hr_g += ((if active { 1.0 } else { 0.0 }) - self.hr_g) * (1.0 / (0.005 * self.fs));
        self.hr_lip += ((self.y / 1.0e-3).tanh().max(0.0) - self.hr_lip) * 0.04;
        if !active { return 0.0; }
        let nf = HIRES[self.hr_idx].f0.len();
        let pos = self.hr_t / HIRES_HOP; let j = pos as usize;
        if j + 1 >= nf { self.hr_idx = usize::MAX; self.hr_over = false; return 0.0; }
        if j != self.hr_j {
            if self.hr_j != usize::MAX && j == self.hr_j + 1 { self.hr_f[0] = self.hr_f[1]; self.hr_a[0] = self.hr_a[1]; self.hr_n[0] = self.hr_n[1]; } else { self.hires_frame(0, j); }
            self.hires_frame(1, j + 1); self.hr_j = j;
        }
        self.hr_t += 1.0;
        let fr = pos.fract();
        let tr = 2f64.powf((self.p.v(K::FPIT) - 0.5) * 1.2);
        let (fa, fb) = (self.hr_f[0], self.hr_f[1]);
        let f0 = if fa > 0.0 && fb > 0.0 { fa * (1.0 - fr) + fb * fr } else { fa.max(fb) } * tr;
        if f0 > 0.0 { self.hr_ph = (self.hr_ph + f0 / self.fs) % 1.0; }
        let (s1, c1) = (2.0 * PI * self.hr_ph).sin_cos();
        let (mut sk, mut ck, mut h) = (s1, c1, 0.0);
        for k in 0..16 {
            if f0 * (k + 1) as f64 > self.fs * 0.45 { break; }
            h += (self.hr_a[0][k] * (1.0 - fr) + self.hr_a[1][k] * fr) * sk;
            let ns = sk * c1 + ck * s1; ck = ck * c1 - sk * s1; sk = ns;
        }
        let w = self.hr_rng.next_bipolar() * 1.732;
        let mut nz = 0.0;
        for b in 0..12 {
            let l = self.hr_n[0][b] * (1.0 - fr) + self.hr_n[1][b] * fr;
            let [b0, b1, b2, a1, a2] = self.hr_bq[b]; let z = &mut self.hr_z[b];
            let y1 = b0 * w + z[0]; z[0] = b1 * w - a1 * y1 + z[1]; z[1] = b2 * w - a2 * y1;
            let y2 = b0 * y1 + z[2]; z[2] = b1 * y1 - a1 * y2 + z[3]; z[3] = b2 * y1 - a2 * y2;
            nz += l * y2 * 10f64.powf(HIRES_NZ_DB[b] / 20.0);
        }
        // the lips let the voice through most while open: a 60 % pulse at the drone's rate
        let pulse = (1.0 - HIRES_PULSE + HIRES_PULSE * self.hr_lip) / (1.0 - 0.5 * HIRES_PULSE);
        (h * self.hr_hg * 10f64.powf(HIRES_HARM_DB / 20.0) + nz * self.hr_ng) * pulse * self.hr_g * (self.hr_s / 0.6) * HIRES_LEVEL
    }
    #[doc(hidden)] pub fn hires_gain(&mut self, h: f64, n: f64) { self.hr_hg = h; self.hr_ng = n; }
    #[doc(hidden)] pub fn hires_play(&mut self, idx: usize) { self.hr_idx = idx.min(HIRES.len() - 1); self.hr_t = 0.0; self.hr_j = usize::MAX; self.hr_s = 0.6; self.hr_over = true; }

    fn render_mono(&mut self, n: usize, out: &mut [f64]) {
        // finish any refit a slice at a time, then cross over to it
        if let Some(j) = self.job.as_mut() {
            if let Some(m) = j.step(120) { self.set = m; self.job = None; self.apply_scale(true); }
        }
        let wn = self.wear.level(WearDomain::Noise) + 0.5 * self.wear.level(WearDomain::Structure);
        let drive = self.p.v(K::ADRV);
        let reso = self.p.v(K::ARES) * 3.9;
        let acid = drive > 0.0 || reso > 0.0 || self.kind == DidgeridooKind::AcidDidge;
        for o in out.iter_mut().take(n) {
            let s0 = self.tick2();
            let s1 = self.tick2();
            let mut x = self.dec[0].decimate(s0, s1);
            // DC blocker
            let y = x - self.dc_x + 0.9995 * self.dc_y; self.dc_x = x; self.dc_y = y; x = y;
            if wn > 0.0 { x += self.rng.next_bipolar() * wn * 0.002 * (self.u.abs() * 400.0).min(1.0); }
            if acid {
                let d = 1.0 + 12.0 * drive;
                let inp = (x * d).tanh() / d.sqrt() - reso * self.lp[3];
                for i in 0..4 { let s = if i == 0 { inp.tanh() } else { self.lp[i - 1] }; self.lp[i] += self.acid_k * (s - self.lp[i]); }
                x = self.lp[3] * (1.0 + reso * 0.5) * if drive > 0.0 { 1.0 } else { 1.0 };
            }
            *o = x;
        }
    }

    pub fn render_stereo(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut buf = [0f64; 256];
        let vol = self.p.v(K::VOL).powi(2) * 1.6;
        let mut i = 0;
        while i < n {
            let m = (n - i).min(256);
            self.render_mono(m, &mut buf);
            self.mic.set(self.p.v(K::RECD), self.fs);
            for k in 0..m {
                let mut x = self.mic.run(buf[k]);
                self.hr_env += (x * x - self.hr_env) * (1.0 / (0.3 * self.fs));
                x += self.hires_tick() * self.hr_env.sqrt();
                let (l, r) = self.amb.process_stereo(x, x);
                // a soft knee above 0.8 so loud calls round off instead of clipping
                let sk = |v: f64| { let a = v.abs(); if a <= 0.8 { v } else { v.signum() * (0.8 + 0.2 * ((a - 0.8) / 0.2).tanh()) } };
                out_l[i + k] = sk(l * vol).clamp(-1.0, 1.0) as f32;
                out_r[i + k] = sk(r * vol).clamp(-1.0, 1.0) as f32;
            }
            i += m;
        }
    }

    fn start(&mut self, note: u8, vel: f64) {
        let was = self.gate;
        self.note = note;
        self.f_target = self.note_hz(note);
        let acc = self.p.v(K::ACC);
        if !was {
            self.f_now = self.f_target;
            self.apply_scale(true);
            self.gate = true; self.step = 7; self.clock = 0.999;
            self.env_to = 1.0; self.env_k = 0.06 - 0.045 * vel * acc;
            self.v += 0.5 * (0.5 + vel); // the first push of air parts the lips
            self.trigger(Ev::Accent, vel * acc * 1.2, 0.0);
        } else if (self.f_target / self.f_now - 1.0).abs() < 1e-3 {
            self.trigger(Ev::Stop, vel * (0.5 + acc), 0.0);
        } else {
            self.trigger(Ev::Accent, vel * acc, 0.0);
        }
        self.vel = vel;
    }
}

// ───────────────────────── host interface
impl PmsInstrument for DidgeridooSynth {
    fn note_on(&mut self, note: u8, velocity: u8) {
        if velocity == 0 { return self.note_off(note); }
        if note >= KEYS_LO { return self.perform_key(note, velocity as f64 / 127.0); }
        self.ks_auto = false;
        self.held.retain(|&n| n != note);
        if self.held.len() < 16 { self.held.push(note); }
        self.start(note, velocity as f64 / 127.0);
    }
    fn note_off(&mut self, note: u8) {
        if note >= KEYS_LO {
            self.ks_held.retain(|&n| n != note);
            if self.ks_held.is_empty() && self.ks_auto && self.held.is_empty() { self.ks_auto = false; self.gate = false; self.env_to = 0.0; self.env_k = 0.07; }
            return;
        }
        self.held.retain(|&n| n != note);
        if let Some(&n) = self.held.last() { if n != self.note { self.start(n, self.vel); } return; }
        if note == self.note || self.held.is_empty() { self.gate = false; self.env_to = 0.0; self.env_k = 0.07; }
    }
    fn control_change(&mut self, cc: u8, value: u8) {
        let v = value as f64 / 127.0;
        match cc {
            2 => self.pressure = v,
            120 | 123 => self.panic(),
            _ => { if let Some(i) = CONTROLS.iter().position(|c| c.cc == Some(cc)) { self.p.values[i] = v; } }
        }
    }
    fn pitch_bend(&mut self, value_14bit: u16) { self.bend = (value_14bit as f64 - 8192.0) / 8192.0 * self.bend_range; }
    fn set_bend_range(&mut self, semitones: f64) { self.bend_range = semitones.clamp(0.0, 24.0); }
    fn channel_pressure(&mut self, v: f64) { self.pressure = v.clamp(0.0, 1.0); }
    fn poly_pressure(&mut self, _note: u8, v: f64) { self.pressure = v.clamp(0.0, 1.0); }
    fn note_bend(&mut self, _note: u8, semitones: f64) { self.bend = semitones; }
    fn note_timbre(&mut self, _note: u8, v: f64) { self.p.values[K::JAW as usize] = v.clamp(0.0, 1.0); }
    fn controls(&self) -> &'static [ControlSpec] { CONTROLS }
    fn set_control(&mut self, id: &str, norm: f64) -> bool { self.p.set(id, norm) }
    fn get_control(&self, id: &str) -> Option<f64> { self.p.get(id) }
    fn set_wear(&mut self, wear: Wear) { self.wear = wear; }
    fn wear(&self) -> Wear { self.wear }
    fn set_tuning_hz(&mut self, a4: f64) { self.a4 = a4.clamp(300.0, 600.0); self.f_target = self.note_hz(self.note); }
    fn set_micro_tuning(&mut self, cents: [f64; 12]) { self.micro = cents; }
    fn panic(&mut self) {
        self.held.clear(); self.gate = false; self.env = 0.0; self.env_to = 0.0; self.p_lung = 0.0;
        self.y = self.lip_y0.max(0.0); self.v = 0.0; self.u = 0.0; self.u_turb_prev = 0.0; self.bore.clear(); self.bore_nz.clear(); self.wg_f = [0.0; NS]; self.wg_b = [0.0; NS]; for q in self.vowel.iter_mut() { q.z = [0.0; 4]; } self.wood_warm.z = [0.0; 4]; self.wood_lp.z = 0.0; self.events.clear(); self.lp = [0.0; 4];
    }
    fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]) { self.render_stereo(out_l, out_r); }
}

#[cfg(test)]
mod tests {
    use super::*;
    const FS: f64 = 48_000.0;

    fn play(s: &mut DidgeridooSynth, note: u8, secs: f64) -> Vec<f32> {
        s.note_on(note, 100);
        let n = (secs * FS) as usize;
        let (mut l, mut r) = (vec![0f32; n], vec![0f32; n]);
        s.render(&mut l, &mut r);
        l
    }
    fn pitch(x: &[f32]) -> f64 {
        // autocorrelation over the steady part
        let x = &x[x.len() / 2..];
        let (lo, hi) = ((FS / 400.0) as usize, (FS / 30.0) as usize);
        let mut best = (0, f64::MIN);
        for lag in lo..hi { let c: f64 = x.iter().zip(&x[lag..]).map(|(a, b)| (*a * *b) as f64).sum(); if c > best.1 { best = (lag, c); } }
        FS / best.0 as f64
    }
    fn rms(x: &[f32]) -> f64 { (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt() }

    #[test]
    fn bore_has_inharmonic_resonances() {
        let s = DidgeridooSynth::new(FS, 1);
        let m = &s.set;
        assert!(m.n > 12, "{} modes", m.n);
        let r = m.f[1] / m.f[0];
        assert!(r > 2.6 && r < 4.2, "second resonance ratio {r}");
    }

    #[test]
    fn every_kind_speaks_in_tune() {
        for (k, note) in [(DidgeridooKind::Yidaki, 40u8), (DidgeridooKind::Mago, 45), (DidgeridooKind::AcidDidge, 38), (DidgeridooKind::Yidaki, 33)] {
            let mut s = DidgeridooSynth::with_kind(k, FS, 3);
            s.set_control("breath_pattern", 0.0);
            let x = play(&mut s, note, 2.0);
            assert!(x.iter().all(|v| v.is_finite()));
            let a = rms(&x[x.len() / 2..]);
            assert!(a > 0.01, "{k:?} too quiet: {a}");
            let f = pitch(&x);
            let cents = 1200.0 * (f / midi_to_hz(note as f64)).log2();
            assert!(cents.abs() < 35.0, "{k:?} note {note} plays {f:.1} Hz ({cents:.0} cents)");
        }
    }

    #[test]
    fn toot_jumps_to_the_horn_note() {
        let mut s = DidgeridooSynth::new(FS, 2);
        s.set_control("toot", 1.0);
        let x = play(&mut s, 40, 2.0);
        // the horn note sits near the second resonance, well above the drone and not on a harmonic of it
        let f = pitch(&x) / midi_to_hz(40.0);
        assert!(f > 1.8 && f < 3.2, "toot ratio {f}");
    }

    #[test]
    fn controls_round_trip_and_all_render() {
        let mut s = DidgeridooSynth::new(FS, 4);
        for c in s.controls() { assert!(s.set_control(c.id, 0.9)); assert_eq!(s.get_control(c.id), Some(0.9)); }
        let x = play(&mut s, 40, 1.5);
        assert!(x.iter().all(|v| v.is_finite()));
    }
}
#[cfg(test)]
mod bank_check {
    use super::*;
    #[test]
    fn mode_has_the_asked_impedance() {
        let fs = 96000.0;
        for (f0, q, r) in [(645.0, 7.0, 1.4e7), (55.0, 40.0, 1.3e7)] {
            for ratio in [0.5, 1.0, 2.0] {
                let mut b: Bank<4> = Bank::new();
                b.set(0, f0, q, r, C::new(1.0, 0.0), fs); b.finish(1);
                let f = f0 * ratio; let mut up = 0.0; let mut pk = 0.0f64;
                for n in 0..(fs as usize) { let u = (2.0 * PI * f * n as f64 / fs).sin() * 1e-3; b.history(up); let p = b.commit(u); up = u; if n > fs as usize / 2 { pk = pk.max(p.abs()); } }
                let want = r / (1.0f64 + (q * (ratio - 1.0 / ratio)).powi(2)).sqrt();
                println!("f0 {f0} ratio {ratio}: |Z| {:.3e} want {:.3e}  instant {:.3e}", pk / 1e-3, want, b.instant);
            }
        }
    }
}



/// Bernoulli flow through a valve of conductance k (area * sqrt(2/rho)) feeding a load whose pressure
/// is q-referenced and rises by a per unit flow: u = k * sqrt(q - a u), signed.
#[inline]
fn valve(k: f64, a: f64, q: f64) -> f64 {
    if k <= 0.0 { return 0.0; }
    if q >= 0.0 { let z = (-a * k + (a * a * k * k + 4.0 * q).sqrt()) * 0.5; k * z } else { let z = (-a * k + (a * a * k * k - 4.0 * q).sqrt()) * 0.5; -k * z }
}

/// Eight octave peaking filters fitted (long-term spectrum, sounding passages only) to the difference
/// between the model and a close field recording of a yidaki: the microphone and room the physics
/// cannot know about. `amount` 0..0.5 fades in the field-yidaki set, 0.5..1 crossfades to the call-session set.
struct MicEq { amount: f64, b: [[f64; 5]; 8], z: [[f64; 4]; 8] }
impl MicEq {
    const F: [f64; 8] = [63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0];
    const G: [f64; 8] = [0.5, -5.6, -2.2, 3.2, 0.2, 0.2, -3.2, 6.6];
    /// The second set: phone recordings of players' calls (bass rolled off).
    const G2: [f64; 8] = [-14.5, -1.4, 0.1, -5.4, -4.5, -10.0, -9.0, -2.0];
    /// dB of the chain's eight peaking bands at frequency f (48 kHz design, as set() builds them).
    fn chain_db(gains: &[f64; 8], f: f64) -> f64 {
        let fs = 48000.0; let w = 2.0 * PI * f / fs; let (c1, s1, c2, s2) = (w.cos(), w.sin(), (2.0 * w).cos(), (2.0 * w).sin());
        let mut db = 0.0;
        for i in 0..8 {
            let a = 10f64.powf(gains[i] / 40.0); let w0 = 2.0 * PI * Self::F[i].min(fs * 0.45) / fs; let al = w0.sin() / 2.0; let cw = w0.cos();
            let (b0, b1, b2, a0, a1, a2) = (1.0 + al * a, -2.0 * cw, 1.0 - al * a, 1.0 + al / a, -2.0 * cw, 1.0 - al / a);
            let (nr, ni) = (b0 + b1 * c1 + b2 * c2, -(b1 * s1 + b2 * s2)); let (dr, di) = (a0 + a1 * c1 + a2 * c2, -(a1 * s1 + a2 * s2));
            db += 10.0 * ((nr * nr + ni * ni) / (dr * dr + di * di)).log10();
        }
        db
    }
    /// The calls were calibrated through the phone chain and keep the spectrum they have there whatever
    /// chain is selected (the phone EQ was fitted on the drone, not on calls).
    fn call_corr(f: f64, amount: f64) -> f64 {
        if amount >= 0.999 { return 0.0; }
        let (wa, wb) = if amount <= 0.5 { (amount * 2.0, 0.0) } else { (2.0 - amount * 2.0, amount * 2.0 - 1.0) };
        let mut g = [0.0; 8]; for i in 0..8 { g[i] = Self::G[i] * wa + Self::G2[i] * wb; }
        Self::chain_db(&Self::G2, f) - Self::chain_db(&g, f)
    }
    fn new() -> Self { Self { amount: -1.0, b: [[1.0, 0.0, 0.0, 0.0, 0.0]; 8], z: [[0.0; 4]; 8] } }
    fn set(&mut self, amount: f64, fs: f64) {
        if (amount - self.amount).abs() < 1e-6 { return; }
        self.amount = amount;
        for i in 0..8 {
            let (wa, wb) = if amount <= 0.5 { (amount * 2.0, 0.0) } else { (2.0 - amount * 2.0, amount * 2.0 - 1.0) };
            let a = 10f64.powf((Self::G[i] * wa + Self::G2[i] * wb) / 40.0);
            let w = 2.0 * PI * Self::F[i].min(fs * 0.45) / fs;
            let al = w.sin() / 2.0;
            let cw = w.cos();
            let a0 = 1.0 + al / a;
            self.b[i] = [(1.0 + al * a) / a0, -2.0 * cw / a0, (1.0 - al * a) / a0, -2.0 * cw / a0, (1.0 - al / a) / a0];
        }
    }
    #[inline] fn run(&mut self, mut x: f64) -> f64 {
        if self.amount <= 0.0 { return x; }
        for i in 0..8 {
            let [b0, b1, b2, a1, a2] = self.b[i];
            let z = &mut self.z[i];
            let y = b0 * x + b1 * z[0] + b2 * z[1] - a1 * z[2] - a2 * z[3];
            z[1] = z[0]; z[0] = x; z[3] = z[2]; z[2] = y;
            x = y;
        }
        x
    }
}


/// RBJ biquad (direct form I) for the vowel formants.
#[derive(Clone, Copy)]
struct Biquad { b: [f64; 5], z: [f64; 4] }
impl Biquad {
    fn new() -> Self { Self { b: [1.0, 0.0, 0.0, 0.0, 0.0], z: [0.0; 4] } }
    fn peak(&mut self, f: f64, q: f64, db: f64, fs: f64) {
        let a = 10f64.powf(db / 40.0); let w = 2.0 * PI * f / fs; let al = w.sin() / (2.0 * q); let c = w.cos(); let a0 = 1.0 + al / a;
        self.b = [(1.0 + al * a) / a0, -2.0 * c / a0, (1.0 - al * a) / a0, -2.0 * c / a0, (1.0 - al / a) / a0];
    }
    fn band(&mut self, f: f64, q: f64, fs: f64) {
        let w = 2.0 * PI * f / fs; let al = w.sin() / (2.0 * q); let c = w.cos(); let a0 = 1.0 + al;
        self.b = [al / a0, 0.0, -al / a0, -2.0 * c / a0, (1.0 - al) / a0];
    }
    fn shelf(&mut self, f: f64, db: f64, fs: f64) {
        let a = 10f64.powf(db / 40.0); let w = 2.0 * PI * f / fs; let c = w.cos(); let al = w.sin() / 2.0 * 2f64.sqrt(); let k = 2.0 * a.sqrt() * al;
        let a0 = (a + 1.0) - (a - 1.0) * c + k;
        self.b = [a * ((a + 1.0) + (a - 1.0) * c + k) / a0, -2.0 * a * ((a - 1.0) + (a + 1.0) * c) / a0, a * ((a + 1.0) + (a - 1.0) * c - k) / a0, 2.0 * ((a - 1.0) - (a + 1.0) * c) / a0, ((a + 1.0) - (a - 1.0) * c - k) / a0];
    }
    #[inline] fn run(&mut self, x: f64) -> f64 {
        let [b0, b1, b2, a1, a2] = self.b; let z = &mut self.z;
        let y = b0 * x + b1 * z[0] + b2 * z[1] - a1 * z[2] - a2 * z[3];
        z[1] = z[0]; z[0] = x; z[3] = z[2]; z[2] = y; y
    }
}


/// This instrument's call-voice response (dB of excess over the drone per unit harmonic) in the 20 envelope bands (150-5000 Hz).
const CALL_RESP: [f64; 20] = [-16.8, -30.8, -22.2, -13.6, -22.2, -18.4, 2.0, 11.5, 2.7, -1.9, -2.7, -7.6, 11.8, 22.6, 6.7, 8.4, 13.7, 14.3, 5.8, 0.7];
/// v12: 230-550 Hz and 1.6 kHz were 9-16 dB too strong in played calls against the recordings' call spectra (+CALL_RESP above).
/// Response of the filler noise bands. Measured against the recordings, added breath noise washed out
/// the calls' structure (their fullness is the lips' chopping of a full harmonic voice), so it is off.
// Off: listening showed the added low noise sounded cloudy (v5); 7.079 was the gap-floor fit.
const BODY_GAIN: f64 = 0.0;
/// Played calls (patterns, falsetto) sit this far under the replay calibration: in the recordings the
/// drone still carries most of the energy below 1 kHz while a call sounds (calls lift the level 3-11 dB and
/// the share above 1 kHz is only about -10 dB); at full calibration level played calls buried the drone.
const PLAYED_CALL_DB: f64 = -3.0;
/// How deeply the lip opening chops the call voice (1 = fully, as in v7) and how human the voice is (0..1).
const CALL_CHOP: f64 = 0.45;
const CALL_HUMAN: f64 = 1.0;
/// How strongly the call voice pushes on the lips (0 = not at all, 1 = its full acoustic pressure in the mouth).
const CALL_PULL: f64 = 1.0;
/// Extend the call voice above 5 kHz (1) or stop at 5.2 kHz as in v7 (0), and how much mouth/tube reverb it gets.
const CALL_HF: f64 = 1.0;
const CALL_REVERB: f64 = 3.0;
const CALL_RT: f64 = 0.35;
/// Per call type (warble, whistle, yips, squeal, chirps, whoops): lip chop depth and breath level above 5 kHz (dB),
/// set so the drone-rate pulsing and the 5-9 kHz share match the six recordings.
const CALL_CHOP_KIND: [f64; 6] = [0.75, 0.75, 0.75, 0.75, 1.0, 1.0];
const CALL_HF_KIND_DB: [f64; 6] = [0.0, -6.0, -10.0, 0.0, -17.0, 0.0];
const CALL_HF_SLOPE: f64 = -24.0;
const CALL_HF_NOISE: f64 = 30.0;
/// Level of the breathy wash against the call's harmonics (dB); -100 turns it off.
/// How much harder the player blows under a call (added lung pressure, relative).
const CALL_PUSH: f64 = 0.05;
/// The bore the calls were calibrated on (conical preset at 94 Hz): its voice transfer per call band, dB.
const CALL_BORE_REF: [f64; 20] = [44.2, 58.5, 48.6, 48.5, 58.6, 51.7, 55.2, 59.6, 59.8, 60.9, 61.9, 62.7, 63.2, 61.5, 66.7, 69.4, 70.6, 70.2, 57.5, 29.3];
/// Per call type (warble, whistle, yips, squeal, chirps, whoops): extra breathy wash and harmonic level (dB),
/// for the types whose energy sat too much on clean harmonics against the recordings.
const CALL_DIFFUSE_KIND_DB: [f64; 6] = [3.0, 0.0, 0.0, 0.0, 2.0, -7.0];
const CALL_HARM_KIND_DB: [f64; 6] = [-4.0, -4.0, 0.0, 0.0, -3.0, 4.0];
/// The warble's falsetto carries strong 3rd-5th harmonics (1.8-4.2 kHz), 8-14 dB over the other calls' shape.
const CALL_MID_KIND_DB: [f64; 6] = [12.0, 4.0, 4.0, 4.0, 4.0, 4.0];
/// No random level wobble on the call (it read as spitting); the lip gate is smoothed so the drone-rate pulsing is round.
const CALL_SHIMMER: f64 = 0.0;
const CALL_GATE_SMOOTH: f64 = 0.02;
/// Per call type level (dB): in the recordings the call band rises 6-22 dB over the drone while a call sounds
/// (warble 16, whistle 19, yips 6, squeal 11, chirps 19, whoops 22); these set ours to the same rise.
const CALL_LEVEL_KIND_DB: [f64; 6] = [1.0, 9.0, -3.0, 3.5, 10.0, 8.0];
/// The warble plays its measured call layer (didgeridoo_hires.rs) instead of the template voice.
const USE_HIRES_WARBLE: bool = true;
/// Lowest MIDI note that is a performance key rather than a drone (all three bores drone below it).
pub const KEYS_LO: u8 = 60;
const HIRES_PULSE: f64 = 0.6;
const HIRES_LEVEL: f64 = 0.75;
// calibrated on the warble replay against the separated recording call (harmonic share 0.82 vs 0.83, bands within 0.5 dB)
const HIRES_HARM_DB: f64 = -2.0;
const HIRES_NZ_DB: [f64; 12] = [-28.9, -29.9, -28.5, -25.5, -30.5, -41.3, -25.5, -29.3, -27.9, -38.6, -37.2, -37.2];
const CALL_DIFFUSE_DB: f64 = 0.0;
/// The reverbed, lip-pushing call voice is louder than v7's dry one; this brings it back to the same level.
const CALL_STYLE_TRIM: f64 = 0.3;
const CALL_TONGUE: f64 = 0.0;
const NOISE_RESP: [f64; 10] = [200.0, 200.0, 200.0, 200.0, 200.0, 200.0, 200.0, 200.0, 200.0, 200.0];
/// Position of a frequency on the 20-band scale.
fn band_pos(f: f64) -> f64 { ((f / 150.0).ln() / (5000.0f64 / 150.0).ln() * 19.0).clamp(0.0, 19.0) }
