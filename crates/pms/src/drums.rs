//! Physical-modeling acoustic drum kit (`src/drums.rs`, 48 kHz, zero dependencies).
//!
//! Every piece rings through measured modes (`modal_bank.rs`): up to 512 damped modes per
//! cymbal and 192-384 per drum, set moving together by one blow, so attacks are coherent and
//! cymbals ring and shimmer instead of hissing. Around them, one `Voice` per piece keeps a
//! short list of membrane modes that drives the snare wires, and a statistical field that only
//! fills the energy the modes leave over. Physics on top of that:
//!   - membranes: tension modulation (pitch glide follows membrane energy), strike position
//!     weighting by the Bessel mode shapes J_m(alpha_mn r), contact time ~ v^-1/5;
//!   - snare wires: lumped strands colliding with the resonant head (unilateral contact,
//!     distributed preload/gap), also driven by kick/tom air coupling (sympathetic buzz);
//!   - hi-hat: one cymbal pair whose loss follows the continuous pedal opening (CC4);
//!   - cymbals: choke as added loss (poly/channel pressure, note 58);
//!   - mics: close (panned), overheads (decorrelated side field, bleed delay), room (FDN).
//! Piece tables live in `drums_kits.rs` (fitted to the references, derived for the rest).

use crate::dsp::Rng;
use crate::instrument::{ControlGroup, ControlSpec, PmsInstrument};
use crate::wear::{Wear, WearDomain};

#[path = "drums_kits.rs"]
mod kits;
use crate::modal_bank::{NB, Bank, Colour, Shape, HAT_CHICK, HAT_CLOSED, HAT_HALF, HAT_OPEN};

pub const CTRL_STRIDE: usize = 32;
pub const DRUM_MODES: usize = 24;
pub const CYMBAL_MODES: usize = 64;
const MAXM: usize = 72;
const CH: usize = CTRL_STRIDE;
const NV: usize = 18;
const TAU: f64 = std::f64::consts::TAU;

const KICK: usize = 0;
const KICK2: usize = 1;
const SNARE: usize = 2;
const RIM: usize = 3;
const STICK: usize = 4;
const TOM0: usize = 5; // 41, 43, 45, 47, 48, 50
const HAT: usize = 11;
const CRASH1: usize = 12;
const CRASH2: usize = 13;
const RIDE: usize = 14;
const BELL: usize = 15;
const SPLASH: usize = 16;
const CHINA: usize = 17;

/// One mode: Hz, T60 s, level dB at full velocity, membrane shape (index into SHAPES, 255 = none).
pub(crate) struct Mode(pub f32, pub f32, pub f32, pub u8);

pub(crate) struct Piece {
    pub modes: &'static [Mode],
    /// Tension modulation: semitones at full energy, exponent on strike amplitude, recovery s.
    pub glide: [f32; 3],
    /// Field band level (dB rms at full velocity) and T60 (s).
    pub field_db: [f32; NB],
    pub field_t60: [f32; NB],
    /// Build-up (energy cascade): fraction that arrives late, arrival time s at 500 Hz and at 8 kHz.
    pub casc: [f32; 3],
    /// Velocity law: level dB at MIDI 35 and at MIDI 85 (re 127), brightness coupling per octave.
    pub vel: [f32; 3],
    pub contact_ms: f32,
    pub pan_db: f32,
    pub width: f32,
    pub mwidth: f32,
    pub room_db: f32,
    pub delay_ms: f32,
    /// Second/third band tables: snare = wire response, hat = closed levels / closed T60 / chick.
    pub alt_db: [f32; NB],
    pub alt_t60: [f32; NB],
    pub alt2_db: [f32; NB],
    /// Snare: wire preload scale, strand Hz, air coupling, wire level dB at MIDI 85, head damping by resting
    /// wires (decay shortens by exp(-k (1 - v))), wire level dB at MIDI 35.
    /// Hat: half-open curve, closed mode dB, closed mode T60 factor, opening of note 46 at CC4 = 0,
    /// opening left by a pedal chick, chick T60 factor, chick lag ms, chick closing time ms.
    pub aux: [f32; 8],
}

pub(crate) struct Kit {
    pub p: [Piece; NV],
    /// Room: T60 low/mid/high s, level dB, predelay ms.
    pub room: [f32; 5],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrumKitPreset {
    StudioMaple,
    RockBirch,
    MetalPunch,
    JazzBop,
    ExtremeBlast,
}

impl DrumKitPreset {
    pub fn from_name(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "rock" | "birch" | "rock_birch" => Self::RockBirch,
            "metal" | "metal_punch" | "metal8" => Self::MetalPunch,
            "jazz" | "bop" | "jazz_bop" => Self::JazzBop,
            "extreme" | "extreme_blast" | "extremeblast" | "blast" | "death" => Self::ExtremeBlast,
            _ => Self::StudioMaple,
        }
    }
    fn kit(self) -> &'static Kit {
        match self {
            Self::StudioMaple => &kits::STUDIO,
            Self::RockBirch => &kits::ROCK,
            Self::MetalPunch => &kits::METAL,
            Self::JazzBop => &kits::JAZZ,
            Self::ExtremeBlast => &kits::EXTREME,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BeaterType {
    Felt,
    Wood,
    Plastic,
}

/// Legacy parameter block (v1 API). The engine state proper is the control table.
#[derive(Clone, Copy, Debug)]
pub struct DrumKitParams {
    pub preset: DrumKitPreset,
    pub beater: BeaterType,
    pub strike_pos: f64,
    pub hihat_open: f64,
    pub snare_tension: f64,
    pub snare_wires: f64,
    pub sympathetic_buzz: f64,
    pub shell_damping: f64,
    pub room_amount: f64,
    pub volume: f64,
}

impl DrumKitParams {
    pub fn for_preset(preset: DrumKitPreset) -> Self {
        let beater = match preset {
            DrumKitPreset::JazzBop => BeaterType::Felt,
            DrumKitPreset::MetalPunch | DrumKitPreset::ExtremeBlast => BeaterType::Plastic,
            _ => BeaterType::Wood,
        };
        Self {
            preset,
            beater,
            strike_pos: 0.25,
            hihat_open: 0.0,
            snare_tension: 0.5,
            snare_wires: 1.0,
            sympathetic_buzz: 0.3,
            shell_damping: 0.5,
            room_amount: 0.5,
            volume: 1.0,
        }
    }
}

/// Bessel J_m(x), power series (accurate for x <= 12).
fn bessel_j(m: u32, x: f64) -> f64 {
    let half = 0.5 * x;
    let mut term = half.powi(m as i32);
    for i in 2..=m {
        term /= i as f64;
    }
    let mut sum = term;
    let neg_q = -0.25 * x * x;
    for k in 1..=24u32 {
        term *= neg_q / ((k * (k + m)) as f64);
        sum += term;
        if term.abs() < 1e-13 {
            break;
        }
    }
    sum
}

/// Circular membrane modes (m, alpha_mn) in rising frequency.
pub(crate) const SHAPES: [(u8, f64); 16] = [
    (0, 2.404826),
    (1, 3.831706),
    (2, 5.135622),
    (0, 5.520078),
    (3, 6.380162),
    (1, 7.015587),
    (4, 7.588342),
    (2, 8.417244),
    (0, 8.653728),
    (5, 8.771484),
    (3, 9.761023),
    (6, 9.936110),
    (1, 10.173468),
    (4, 11.064709),
    (7, 11.086370),
    (2, 11.619841),
];

/// Coupled-form (complex phasor) modal oscillator, kept for API compatibility and tests.
#[derive(Clone, Copy)]
pub struct ModalOsc {
    re: f64,
    im: f64,
    c: f64,
    s: f64,
    pub weight: f64,
}

impl ModalOsc {
    pub fn new(fs: f64, hz: f64, t60: f64, weight: f64, _m: u8, _alpha: f64) -> Self {
        let mut o = Self { re: 0.0, im: 0.0, c: 1.0, s: 0.0, weight };
        o.set_freq_t60(fs, hz, t60);
        o
    }
    pub fn set_freq_t60(&mut self, fs: f64, hz: f64, t60: f64) {
        let r = (-6.907755 / (t60.max(1e-3) * fs)).exp();
        let (s, c) = (TAU * hz.min(0.45 * fs) / fs).sin_cos();
        self.c = r * c;
        self.s = r * s;
    }
    #[inline]
    pub fn process(&mut self, exc: f64) -> f64 {
        let re = self.c * self.re - self.s * self.im + exc * self.weight;
        self.im = self.s * self.re + self.c * self.im;
        self.re = re;
        self.im
    }
    pub fn energy(&self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    pub fn reset(&mut self) {
        self.re = 0.0;
        self.im = 0.0;
    }
}

#[inline]
fn db(x: f64) -> f64 {
    10f64.powf(x / 20.0)
}

/// Field bands are mel-spaced (35 Hz .. 16 kHz in 49 steps, two steps per band): the ear's
/// resolution, and the resolution at which unresolved cymbal modes are described.
fn mel_hz(i: f64) -> f64 {
    let mel = |h: f64| 2595.0 * (1.0 + h / 700.0).log10();
    let m = mel(35.0) + i * (mel(16_000.0) - mel(35.0)) / 49.0;
    700.0 * (10f64.powf(m / 2595.0) - 1.0)
}

#[inline]
fn band_hz(b: usize) -> f64 {
    mel_hz(2.0 * b as f64 + 1.5)
}

/// Band table read at frequency band_hz(b) / ratio (linear in mel between band centres).
fn table_at(t: &[f32; NB], b: usize, ratio: f64) -> f64 {
    if (ratio - 1.0).abs() < 1e-9 {
        return t[b] as f64;
    }
    let mel = |h: f64| 2595.0 * (1.0 + h / 700.0).log10();
    let step = (mel(16_000.0) - mel(35.0)) / 49.0;
    let x = (((mel(band_hz(b) / ratio) - mel(35.0)) / step - 1.5) / 2.0).clamp(0.0, (NB - 1) as f64);
    let i = (x as usize).min(NB - 2);
    let f = x - i as f64;
    t[i] as f64 * (1.0 - f) + t[i + 1] as f64 * f
}

/// |FT| of a raised-cosine contact pulse of length tau at frequency f (x = f tau), unit DC.
fn pulse_gain(x: f64) -> f64 {
    let d = 1.0 - x * x;
    if d.abs() < 1e-3 {
        return 0.5;
    }
    let s = if x.abs() < 1e-6 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
    (s / d).abs()
}

/// Shared band-pass bank (two cascaded sections per band, 12 dB/octave skirts) and its
/// white-noise normalisation.
struct Bands {
    b0: [f64; NB],
    a1: [f64; NB],
    a2: [f64; NB],
    norm: [f64; NB],
}

impl Bands {
    fn new(fs: f64) -> Self {
        let mut s = Self { b0: [0.0; NB], a1: [0.0; NB], a2: [0.0; NB], norm: [1.0; NB] };
        for b in 0..NB {
            let w = TAU * band_hz(b).min(0.45 * fs) / fs;
            let q = 0.644 * band_hz(b) / (mel_hz(2.0 * b as f64 + 2.5) - mel_hz(2.0 * b as f64 + 0.5));
            let alpha = w.sin() / (2.0 * q);
            let a0 = 1.0 + alpha;
            s.b0[b] = alpha / a0;
            s.a1[b] = -2.0 * w.cos() / a0;
            s.a2[b] = (1.0 - alpha) / a0;
            // noise gain: sum of the squared impulse response
            let (mut z, mut e) = ([0.0; 4], 0.0);
            for i in 0..6000 {
                let y = bp2(s.b0[b], s.a1[b], s.a2[b], &mut z, if i == 0 { 1.0 } else { 0.0 });
                e += y * y;
            }
            s.norm[b] = 1.0 / e.sqrt();
        }
        s
    }
}

/// Two cascaded band-pass sections (transposed direct form II).
#[inline(always)]
fn bp2(b0: f64, a1: f64, a2: f64, z: &mut [f64; 4], x: f64) -> f64 {
    let y = b0 * x + z[0];
    z[0] = -a1 * y + z[1];
    z[1] = -b0 * x - a2 * y;
    let w = b0 * y + z[2];
    z[2] = -a1 * w + z[3];
    z[3] = -b0 * y - a2 * w;
    w
}

/// Loudness against strike strength, dB re full velocity.
fn vel_curve(sp: &Piece, u: f64) -> f64 {
    let (ls, lm) = (sp.vel[0] as f64, sp.vel[1] as f64);
    if u >= 0.667 {
        lm * (1.0 - u) / 0.333
    } else {
        lm + (ls - lm) * (0.667 - u) / 0.397
    }
}

#[derive(Clone, Copy, Default)]
struct Hit {
    wait: i32,
    vel: f32,
    /// Band table: 0 = field, 1 = alt, 2 = alt2.
    tbl: u8,
    gain_db: f32,
    /// Extra level on the modes only (dB) and spectral tilt of the field (dB per octave re 1 kHz).
    mode_db: f32,
    tilt: f32,
    /// Radial strike position 0..1, negative = piece default.
    pos: f32,
    /// Extra delay ms (the clap of a foot chick follows the first touch of the cymbals).
    lag: f32,
    /// 0 = strike the modal bank at this level, 1 = leave it alone, 2 = strike it at full level.
    bank: u8,
}

/// Per-voice settings derived from controls and wear.
#[derive(Clone, Copy)]
struct Trim {
    tune: f64,
    stretch: f64,
    t60: f64,
    t60_tilt: f64,
    field_t60: f64,
    contact: f64,
    glide: f64,
    dyn_scale: f64,
    ghost: f64,
    field_db: f64,
    field_tilt: f64,
    casc: f64,
    scatter: f64,
    width: f64,
    pan: f64,
    detune: f64,
    dent: f64,
    split: f64,
    crack: f64,
    floor_open: f64,
    seed: u64,
}

struct Voice {
    /// Measured modes (one set, or closed/chick/half/open for the hat). They carry the sound; the
    /// short list below then only moves the snare wires, and the field only fills what they leave.
    banks: Vec<Bank>,
    bsh: f64,
    sp: &'static Piece,
    id: usize,
    fs: f64,
    n: usize,
    nsplit: usize,
    hz: [f64; MAXM],
    lnr: [f64; MAXM],
    cs: [f64; MAXM],
    sn: [f64; MAXM],
    re: [f64; MAXM],
    im: [f64; MAXM],
    w: [f64; MAXM],
    gm: [f64; MAXM],
    gs: [f64; MAXM],
    posw: [f64; MAXM],
    ur: [f64; MAXM],
    ui: [f64; MAXM],
    un: [f64; MAXM],
    pm: [f64; MAXM],
    kap: [f64; MAXM],
    tb: [f64; NB],
    pend: bool,
    pl: usize,
    pn: usize,
    zm: [[f64; 4]; NB],
    zs: [[f64; 4]; NB],
    fa: [f64; NB],
    pf: [f64; NB],
    ps: [f64; NB],
    fdec: [f64; NB],
    tf: f64,
    e_gl: f64,
    noise: u64,
    q: [Hit; 4],
    active: bool,
    dirty: bool,
    tr: Trim,
    bend: f64,
    choke: f64,
    choke_cur: f64,
    open: f64,
    open_tgt: f64,
    crack_env: f64,
    last_l: f64,
    last_u: f64,
    tmul: f64,
    xref: f64,
    gl: f64,
    gr: f64,
    send: f64,
}

impl Voice {
    fn new(sp: &'static Piece, id: usize, fs: f64, seed: u64, tr: Trim) -> Self {
        let n = sp.modes.len().min(MAXM - 6);
        let mut v = Self {
            sp,
            banks: Vec::new(),
            bsh: -1.0,
            id,
            fs,
            n,
            nsplit: 0,
            hz: [0.0; MAXM],
            lnr: [0.0; MAXM],
            cs: [1.0; MAXM],
            sn: [0.0; MAXM],
            re: [0.0; MAXM],
            im: [0.0; MAXM],
            w: [0.0; MAXM],
            gm: [0.0; MAXM],
            gs: [0.0; MAXM],
            posw: [1.0; MAXM],
            ur: [1.0; MAXM],
            ui: [0.0; MAXM],
            un: [1.0; MAXM],
            pm: [0.0; MAXM],
            kap: [0.0; MAXM],
            tb: [0.05; NB],
            pend: false,
            pl: 0,
            pn: 0,
            zm: [[0.0; 4]; NB],
            zs: [[0.0; 4]; NB],
            fa: [0.0; NB],
            pf: [0.0; NB],
            ps: [0.0; NB],
            fdec: [0.0; NB],
            tf: 1.0,
            e_gl: 0.0,
            noise: seed | 1,
            q: [Hit::default(); 4],
            active: false,
            dirty: true,
            tr,
            bend: 1.0,
            choke: 0.0,
            choke_cur: 0.0,
            open: 1.0,
            open_tgt: 1.0,
            crack_env: 0.0,
            last_l: 0.0,
            last_u: 1.0,
            tmul: 1.0,
            xref: 1.0,
            gl: 1.0,
            gr: 1.0,
            send: 0.0,
        };
        v.xref = sp.modes.iter().take(n).map(|m| db(m.2 as f64)).sum::<f64>().max(1e-9);
        v.update();
        v
    }

    fn is_hat(&self) -> bool {
        self.id == HAT
    }
    fn is_drum(&self) -> bool {
        self.id < HAT
    }

    /// Hi-hat opening 0..1 -> loss interpolation variable (the half-open clip pins the curve).
    fn hat_s(&self, open: f64) -> f64 {
        let half = (self.sp.aux[0] as f64).clamp(0.02, 0.98);
        open.clamp(0.0, 1.0).powf(half.ln() / 0.5f64.ln())
    }

    /// Arrival time of late (cascaded) energy at frequency f.
    fn casc_tau(&self, f: f64) -> f64 {
        let (a, b) = ((self.sp.casc[1] as f64).max(1e-4), (self.sp.casc[2] as f64).max(1e-4));
        (a.ln() + (b.ln() - a.ln()) * ((f / 500.0).max(1.0).ln() / 16f64.ln()).min(1.0)).exp() / self.tr.casc.max(0.05)
    }

    /// Recompute mode frequencies, losses and gains from the piece table, controls and wear.
    fn update(&mut self) {
        let (sp, tr, fs) = (self.sp, self.tr, self.fs);
        let f0 = sp.modes.first().map_or(100.0, |m| m.0 as f64);
        let drum = self.is_drum();
        let s = if self.is_hat() { self.hat_s(self.open.max(tr.floor_open)) } else { 1.0 };
        let glide = if self.e_gl > 1e-5 { 2f64.powf(sp.glide[0] as f64 * tr.glide * self.e_gl / 12.0) } else { 1.0 };
        let extra = self.choke_cur * 90.0;
        let w = Wear { amount: 1.0, seed: tr.seed, trim: [1.0; 5] };
        self.nsplit = 0;
        for k in 0..self.n {
            let m = &sp.modes[k];
            let mut hz = m.0 as f64;
            if drum {
                hz = f0 * (1.0 + (hz / f0 - 1.0) * tr.stretch);
            }
            if tr.detune > 0.0 || tr.dent > 0.0 {
                let p = (self.id * 97 + k) as u32;
                hz *= 2f64.powf((tr.detune * 0.35 * w.part_gauss(p, 2) + tr.dent * 0.5 * w.part_gauss(p, 3)) / 12.0);
            }
            hz *= tr.tune * self.bend;
            self.hz[k] = hz;
            let oct = (m.0 as f64 / f0).max(1e-3).log2();
            let mut t60 = m.1 as f64 * tr.t60 * tr.t60_tilt.powf(oct.clamp(-1.0, 6.0)) * if self.id == SNARE { self.tmul } else { 1.0 };
            let mut g = db(m.2 as f64);
            if self.is_hat() {
                t60 *= (sp.aux[2] as f64).max(1e-3).powf(1.0 - s);
                g *= db(sp.aux[1] as f64 * (1.0 - s));
            }
            self.lnr[k] = -(6.907755 / t60.max(2e-3) + extra) / fs;
            let (sn, cs) = (TAU * (hz * if m.3 != 255 { glide } else { 1.0 }).min(0.47 * fs) / fs).sin_cos();
            let r = self.lnr[k].exp();
            self.cs[k] = cs * r;
            self.sn[k] = sn * r;
            let sign = if (k * 7 + self.id) % 3 == 0 { -1.0 } else { 1.0 };
            self.gm[k] = g;
            self.gs[k] = g * sp.mwidth as f64 * tr.width * sign;
            self.kap[k] = (1.0 / (self.casc_tau(hz) * fs)).min(1.0);
            // uneven lug tension lifts the degeneracy of the m >= 1 modes: a detuned twin fades in
            if drum && tr.split > 0.0 && m.3 != 255 && SHAPES[m.3 as usize % 16].0 > 0 && self.nsplit < 6 {
                let j = self.n + self.nsplit;
                let p = (self.id * 97 + k) as u32;
                let hz2 = (hz * (1.0 + tr.split * 0.035 * (1.0 + w.part(p, 5).abs()))).min(0.47 * fs);
                let (sn, cs) = (TAU * hz2 * glide / fs).sin_cos();
                self.hz[j] = hz2;
                self.lnr[j] = self.lnr[k];
                self.cs[j] = cs * r;
                self.sn[j] = sn * r;
                self.gm[j] = g * (tr.split * 2.0).min(1.0) * 0.7;
                self.gs[j] = -self.gs[k];
                self.posw[j] = self.posw[k];
                self.nsplit += 1;
            }
        }
        for b in 0..NB {
            let mut t = sp.field_t60[b] as f64;
            if self.is_hat() {
                t = ((1.0 - s) * (sp.alt_t60[b] as f64).max(1e-3).ln() + s * t.max(1e-3).ln()).exp();
            }
            t *= tr.field_t60 * self.tmul;
            self.fdec[b] = (-(6.907755 / t.max(2e-3) + extra) / fs).exp();
            self.tb[b] = self.casc_tau(band_hz(b));
        }
        if !self.banks.is_empty() {
            self.shape_banks(s, extra);
        }
        let pan = sp.pan_db as f64 * tr.pan;
        self.gl = db(0.5 * pan);
        self.gr = db(-0.5 * pan);
        self.send = db(sp.room_db as f64);
        self.dirty = false;
    }

    /// Pedal opening on the scale of the hat captures: 0 closed, 1 half open, 2 wide open.
    fn hat_step(&self, open: f64) -> f64 {
        let lo = self.sp.aux[3] as f64;
        let half = (lo + (1.0 - lo) * 64.0 / 127.0).clamp(0.05, 0.95);
        if open <= half { open.max(0.0) / half } else { 1.0 + (open.min(1.0) - half) / (1.0 - half) }
    }

    fn shape_banks(&mut self, s: f64, choke: f64) {
        let (sp, tr) = (self.sp, self.tr);
        let drum = self.is_drum();
        let bend = if sp.glide[0] != 0.0 { 2f64.powf(sp.glide[0] as f64 * (tr.glide - 1.0) * self.e_gl / 12.0) } else { 1.0 };
        let (tune, t60) = (tr.tune * self.bend * bend, tr.t60 * if self.id == SNARE { self.tmul } else { 1.0 });
        // tension glide moves every block: only follow it when it is audible or something else changed
        let key = tune * 1e3 + t60 * 7.0 + tr.t60_tilt * 3.0 + s * 11.0 + choke * 13.0 + (tr.detune + tr.dent) * 17.0 + (tr.seed % 1009) as f64 + tr.stretch * 19.0;
        if (key - self.bsh).abs() < 1e-4 {
            return;
        }
        self.bsh = key;
        let hat = self.is_hat();
        let step = self.hat_step(self.open.max(tr.floor_open));
        for (i, b) in self.banks.iter_mut().enumerate() {
            // pressing the pedal clamps whatever was ringing more openly
            let pedal = if hat { [0.0, 0.0, 14.0, 22.0][i.min(3)] * (if i == 2 { 1.0 - step } else { 1.0 - 0.5 * step }).clamp(0.0, 1.0).powi(2) } else { 0.0 };
            b.shape(
                Shape { tune, t60, t60_tilt: tr.t60_tilt * if drum { tr.stretch } else { 1.0 }, detune: tr.detune * 0.35 + tr.dent * 0.5, seed: tr.seed },
                choke * 0.35 + pedal,
            );
        }
    }

    /// Strike the measured modes; returns the share of each band left to the field, dB.
    fn strike_banks(&mut self, h: Hit, l: f64, rng: &mut Rng) -> [f64; NB] {
        let (sp, tr) = (self.sp, self.tr);
        let mut mix = [1.0, 0.0, 0.0, 0.0];
        if self.is_hat() {
            mix = if h.tbl == 2 {
                [0.0, 1.0, 0.0, 0.0]
            } else {
                let o = self.hat_step(self.open_tgt.max(tr.floor_open));
                let (x, y) = (o.min(1.0), (o - 1.0).max(0.0));
                [(1.0 - x).sqrt(), 0.0, (x * (1.0 - y)).sqrt(), y.sqrt()]
            };
        } else if self.banks.len() > 1 {
            // the same body analysed at several strengths: a soft stroke is not a scaled hard one
            mix = [0.0; 4];
            let u = h.vel as f64;
            let j = self.banks.iter().take_while(|b| b.u < u).count().clamp(1, self.banks.len() - 1);
            let x = ((u - self.banks[j - 1].u) / (self.banks[j].u - self.banks[j - 1].u)).clamp(0.0, 1.0);
            // two strengths sounding together smear the attack, so the hand-over is short
            let x = (2.5 * (x - 0.3) + 0.5).clamp(0.0, 1.0);
            (mix[j - 1], mix[j]) = ((1.0 - x).sqrt(), x.sqrt());
        }
        let mut rest = [0.0; NB];
        let dice = std::array::from_fn(|i| if i < 3 { TAU * rng.next_unipolar() } else { rng.next_bipolar() });
        for (b, m) in self.banks.iter_mut().zip(mix) {
            for (r, x) in rest.iter_mut().zip(b.rest) {
                *r += m * m * 10f64.powf(x as f64 / 10.0);
            }
            if h.bank == 1 {
                continue;
            }
            let own = vel_curve(sp, b.u);
            let level = l - own - if h.bank == 2 { h.gain_db as f64 } else { 0.0 };
            b.strike(
                Colour { level, beta: sp.vel[2] as f64, tilt: tr.field_tilt + h.tilt as f64, high: tr.field_db + h.mode_db as f64, scatter: 1.5 * tr.scatter, dice },
                m,
            );
        }
        rest.map(|r| 10.0 * r.max(1e-9).log10())
    }

    fn queue(&mut self, mut h: Hit) {
        let lag = h.lag as f64;
        h.wait = (((self.sp.delay_ms as f64 + lag) * 1e-3 * self.fs) as i32).max(0) + 1;
        let i = (0..4).find(|&i| self.q[i].wait <= 0).unwrap_or(0);
        self.q[i] = h;
        self.active = true;
    }

    fn next_wait(&self) -> usize {
        self.q.iter().filter(|h| h.wait > 0).map(|h| h.wait as usize).min().unwrap_or(CH)
    }

    fn strike(&mut self, h: Hit, rng: &mut Rng) {
        let (sp, tr) = (self.sp, self.tr);
        let u = (h.vel as f64).clamp(0.0, 1.0);
        let scat = tr.scatter;
        let mut l = vel_curve(sp, u) * tr.dyn_scale
            + tr.ghost * (1.0 - u)
            + h.gain_db as f64
            + scat * 1.2 * rng.next_bipolar();
        l = l.min(12.0);
        self.last_l = l;
        self.last_u = u;
        let beta = sp.vel[2] as f64;
        let amp = db(l).min(2.0);
        let tau0 = (sp.contact_ms as f64 * 1e-3 * tr.contact).max(4.0 / self.fs);
        let tau = (tau0 * amp.max(1e-3).powf(-0.2)).min(3.0 * tau0);
        self.pn = ((tau * self.fs) as usize).clamp(3, 2000);
        self.pl = 0;
        let s = if self.is_hat() { self.hat_s(self.open_tgt.max(tr.floor_open)) } else { 1.0 };
        let r = if h.pos >= 0.0 { h.pos as f64 } else { 0.25 };
        let res = !self.is_drum();
        let fr = (sp.casc[0] as f64).clamp(0.0, 0.995);
        let banked = !self.banks.is_empty();
        let rest = if banked { self.strike_banks(h, l, rng) } else { [0.0; NB] };
        for k in 0..self.n + self.nsplit {
            let (hz0, shape) = if k < self.n { (sp.modes[k].0 as f64, sp.modes[k].3) } else { (self.hz[k], 255) };
            let tilt = (1.0 + beta * (hz0 / 500.0).max(1e-3).log2()).clamp(0.3, 2.5);
            let mut wk = db(l * tilt + h.mode_db as f64) / if res { 1.0 } else { pulse_gain(self.hz[k] * tau0).max(0.05) };
            if k < self.n {
                if shape != 255 {
                    let (m, a) = SHAPES[shape as usize % 16];
                    let (j, j0) = (bessel_j(m as u32, a * r), bessel_j(m as u32, a * 0.25));
                    let p = if j0.abs() > 0.05 { (j / j0).abs() } else { 1.0 };
                    // the references barely react to CC1: the head response is partly diffuse
                    self.posw[k] = 1.0 + 0.5 * (p.clamp(0.25, 2.5) - 1.0);
                }
                wk *= self.posw[k] * (1.0 + 0.25 * scat * rng.next_bipolar());
            } else {
                wk *= self.posw[k];
            }
            if res && banked {
                continue;
            }
            if res {
                // plate modes are fed over time by the cascade, each with its own phase
                let (si, co) = (TAU * rng.next_unipolar()).sin_cos();
                self.ur[k] = co;
                self.ui[k] = si;
                self.un[k] = 1.0;
                self.w[k] = wk * (1.0 - fr);
                self.pm[k] += wk * fr;
                self.pend = true;
            } else {
                self.w[k] = wk;
            }
        }
        let tbl = match h.tbl {
            1 => &sp.alt_db,
            2 => &sp.alt2_db,
            _ => &sp.field_db,
        };
        let shift = tr.tune * self.bend;
        for b in 0..NB {
            let fb = band_hz(b);
            let oct = (fb / 500.0).log2();
            // a retuned or resized piece carries its whole spectrum with it
            let mut g = table_at(tbl, b, shift);
            if self.is_hat() && h.tbl == 0 {
                g = (1.0 - s) * table_at(&sp.alt_db, b, shift) + s * g;
            }
            let lb = rest[b] + g + l * (1.0 + beta * oct).clamp(0.3, 2.5) + tr.field_db + (tr.field_tilt + h.tilt as f64) * (fb / 1000.0).log2();
            let e = 10f64.powf(lb / 10.0);
            self.pf[b] += e * (1.0 - fr);
            self.ps[b] += e * fr;
        }
        self.tf = (0.5 * tau).max(1.5 / self.fs);
        if self.id == SNARE {
            // a soft stroke leaves the wires lying on the head, where they soak up its ring
            // (the measured banks already hold the decay at each strength)
            self.tmul = if banked { 1.0 } else { (-(sp.aux[4] as f64) * (1.0 - u)).exp() };
            self.dirty = true;
        }
        if self.is_hat() {
            // foot chick: the two cymbals clap shut on a cushion of air, slower to speak and to die than a stick hit
            let chick = h.tbl == 2;
            self.tmul = if chick { (sp.aux[5] as f64).max(0.05) } else { 1.0 };
            if chick {
                self.tf = self.tf.max(sp.aux[7] as f64 * 1e-3);
            }
            self.dirty = true;
        }
        if sp.glide[0] != 0.0 {
            self.e_gl = self.e_gl.max(amp.min(1.0).powf(sp.glide[1] as f64));
        }
        self.active = true;
    }

    /// Render n <= CH samples: `xh` = modes only (head motion), `mid`/`side` = full piece.
    fn run(&mut self, n: usize, bands: &Bands, rng: &mut Rng, mid: &mut [f64; CH], side: &mut [f64; CH], xh: &mut [f64; CH], lr: &mut [[f64; CH]; 2]) {
        for i in 0..4 {
            if self.q[i].wait > 0 {
                self.q[i].wait -= n as i32;
                if self.q[i].wait <= 0 {
                    let h = self.q[i];
                    self.strike(h, rng);
                }
            }
        }
        let fs = self.fs;
        let mut moving = false;
        if (self.open - self.open_tgt).abs() > 1e-4 {
            self.open += (self.open_tgt - self.open) * (1.0 - (-(n as f64) / (0.012 * fs)).exp());
            moving = true;
        }
        if (self.choke_cur - self.choke).abs() > 1e-4 {
            self.choke_cur += (self.choke - self.choke_cur) * (1.0 - (-(n as f64) / (0.008 * fs)).exp());
            moving = true;
        }
        if self.e_gl > 1e-5 {
            self.e_gl *= (-(n as f64) / ((self.sp.glide[2] as f64).max(1e-3) * fs)).exp();
            moving = true;
        }
        if moving || self.dirty {
            self.update();
        }
        let mut f = [0.0; CH];
        let forced = self.pl < self.pn;
        if forced {
            for x in f.iter_mut().take(n) {
                if self.pl < self.pn {
                    *x = (1.0 - (TAU * (self.pl as f64 + 0.5) / self.pn as f64).cos()) / self.pn as f64;
                    self.pl += 1;
                }
            }
        }
        let mut e = 0.0;
        let mut pend_e = 0.0;
        for k in 0..self.n + self.nsplit {
            let (c, s, g, gs) = (self.cs[k], self.sn[k], self.gm[k], self.gs[k]);
            let (mut re, mut im) = (self.re[k], self.im[k]);
            if self.pend {
                let (mut ur, mut ui, mut un, mut pm) = (self.ur[k], self.ui[k], self.un[k], self.pm[k]);
                let (w, kap, r) = (self.w[k], self.kap[k], self.lnr[k].exp());
                for i in 0..n {
                    let t = c * ur - s * ui;
                    ui = s * ur + c * ui;
                    ur = t;
                    un *= r;
                    let d = pm * kap;
                    pm -= d;
                    let a = (w * f[i] + d) / un;
                    let t = c * re - s * im + a * ur;
                    im = s * re + c * im + a * ui;
                    re = t;
                    xh[i] += im * g;
                    side[i] += im * gs;
                }
                pend_e += pm;
                self.ur[k] = ur;
                self.ui[k] = ui;
                self.un[k] = un;
                self.pm[k] = pm;
            } else if forced {
                let w = self.w[k];
                for i in 0..n {
                    let t = c * re - s * im + w * f[i];
                    im = s * re + c * im;
                    re = t;
                    xh[i] += im * g;
                    side[i] += im * gs;
                }
            } else if re * re + im * im > 1e-24 {
                for i in 0..n {
                    let t = c * re - s * im;
                    im = s * re + c * im;
                    re = t;
                    xh[i] += im * g;
                    side[i] += im * gs;
                }
            } else {
                re = 0.0;
                im = 0.0;
            }
            self.re[k] = re;
            self.im[k] = im;
            e += (re * re + im * im) * g * g;
        }
        if self.pend && pend_e < 1e-9 && !forced {
            self.pend = false;
            self.pm = [0.0; MAXM];
        }
        e += pend_e;
        if self.banks.is_empty() {
            mid[..n].copy_from_slice(&xh[..n]);
        } else {
            side[..n].fill(0.0);
            let [l, r] = lr;
            for b in self.banks.iter_mut().filter(|b| b.live) {
                b.run(n, l, r);
                e += 1e-9;
            }
        }
        let kf = (n as f64 / (self.tf * fs)).min(1.0);
        let width = self.sp.width as f64 * self.tr.width;
        for b in 0..NB {
            if self.pf[b] + self.ps[b] > 1e-22 {
                let ks = (n as f64 / (self.tb[b] * fs)).min(1.0);
                let t = self.pf[b] * kf + self.ps[b] * ks;
                self.pf[b] -= self.pf[b] * kf;
                self.ps[b] -= self.ps[b] * ks;
                self.fa[b] = (self.fa[b] * self.fa[b] + t).sqrt();
                e += self.pf[b] + self.ps[b];
            } else {
                self.pf[b] = 0.0;
                self.ps[b] = 0.0;
            }
            let mut a = self.fa[b];
            if a < 1e-9 {
                self.fa[b] = 0.0;
                continue;
            }
            e += a * a;
            let (b0, a1, a2, d) = (bands.b0[b], bands.a1[b], bands.a2[b], self.fdec[b]);
            let nrm = bands.norm[b] * 1.7320508 / 2147483648.0;
            let (mut zm, mut zs) = (self.zm[b], self.zs[b]);
            let mut z = self.noise;
            for i in 0..n {
                z ^= z << 13;
                z ^= z >> 7;
                z ^= z << 17;
                let ym = bp2(b0, a1, a2, &mut zm, (z as u32 as i32) as f64);
                let ys = bp2(b0, a1, a2, &mut zs, ((z >> 32) as u32 as i32) as f64);
                let g = a * nrm;
                mid[i] += g * ym;
                side[i] += g * width * ys;
                a *= d;
            }
            self.noise = z;
            self.fa[b] = a;
            self.zm[b] = zm;
            self.zs[b] = zs;
        }
        // a cracked cymbal rattles along its crack: amplitude-dependent intermodulation
        if self.tr.crack > 0.0 {
            let c = self.tr.crack;
            for i in 0..n {
                let a = (mid[i] + 0.5 * (lr[0][i] + lr[1][i])).abs();
                self.crack_env += (a - self.crack_env) * 0.003;
                let g = 1.0 + c * 0.7 * (a / (self.crack_env + 1e-7) - 1.0).clamp(-1.0, 2.0);
                mid[i] *= g;
                lr[0][i] *= g;
                lr[1][i] *= g;
            }
        }
        if e < 1e-17 && !forced && self.q.iter().all(|h| h.wait <= 0) {
            self.silence();
        }
    }

    fn silence(&mut self) {
        self.re = [0.0; MAXM];
        self.im = [0.0; MAXM];
        self.zm = [[0.0; 4]; NB];
        self.zs = [[0.0; 4]; NB];
        self.fa = [0.0; NB];
        self.pf = [0.0; NB];
        self.ps = [0.0; NB];
        self.pl = self.pn;
        self.pm = [0.0; MAXM];
        self.pend = false;
        self.e_gl = 0.0;
        self.crack_env = 0.0;
        self.active = false;
        self.dirty = true;
    }

    fn reset(&mut self) {
        for b in &mut self.banks {
            b.reset();
        }
        self.q = [Hit::default(); 4];
        self.choke = 0.0;
        self.choke_cur = 0.0;
        self.silence();
    }
}

const NS: usize = 6;
/// Preload of the wire strands against the head, in units of the preload scale. A strand
/// only leaves the head (and chatters) while the head accelerates away faster than the
/// strand's tension can follow, so strands drop out one by one as the head rings down.
const STRAND: [f64; NS] = [-0.02, -0.08, -0.25, -0.6, -1.2, -2.0];

/// Snare wires (also reused for hardware rattle): strands as mass-spring oscillators in
/// unilateral contact with a moving surface. Every re-impact after a flight sets the
/// strand's coils chattering (a short noise burst, strength compressed by coil compliance);
/// a strand that stays in contact is silent.
struct Wires {
    fs: f64,
    y: [f64; NS],
    v: [f64; NS],
    gap: [f64; NS],
    w2: [f64; NS],
    touch: [bool; NS],
    env: [f64; NS],
    xz: f64,
    edec: f64,
    k: f64,
    zm: [[f64; 4]; NB],
    zs: [[f64; 4]; NB],
    g: [f64; NB],
    width: f64,
    rough: f64,
    act: f64,
    noise: u64,
}

impl Wires {
    fn new(fs: f64, seed: u64) -> Self {
        let mut w = Self {
            fs,
            y: [0.0; NS],
            v: [0.0; NS],
            gap: [0.0; NS],
            w2: [0.0; NS],
            touch: [true; NS],
            env: [0.0; NS],
            xz: 0.0,
            edec: (-1.0 / (0.012 * fs)).exp(),
            k: (TAU * 3000.0f64).powi(2),
            zm: [[0.0; 4]; NB],
            zs: [[0.0; 4]; NB],
            g: [0.0; NB],
            width: 0.5,
            rough: 0.75,
            act: 0.0,
            noise: seed | 1,
        };
        w.set(0.05, 0.0, 420.0, &[-60.0; NB], 0.0, 0.0);
        w.reset();
        w
    }

    /// gap scale, preload shift (tension), strand resonance Hz, band table, level dB, tilt dB/oct.
    fn set(&mut self, scale: f64, shift: f64, hz: f64, tbl: &[f32; NB], level_db: f64, tilt: f64) {
        for i in 0..NS {
            // keep each strand on its (moving) rest position so a control change cannot ring
            let rest0 = -self.k * self.gap[i].min(0.0) / (self.w2[i] + self.k).max(1.0);
            self.gap[i] = scale * (STRAND[i] - shift);
            self.w2[i] = (TAU * hz * (0.7 + 0.12 * i as f64)).powi(2);
            self.y[i] += -self.k * self.gap[i].min(0.0) / (self.w2[i] + self.k) - rest0;
        }
        for b in 0..NB {
            self.g[b] = db(tbl[b] as f64 + level_db + tilt * (band_hz(b) / 1000.0).log2());
        }
    }

    fn reset(&mut self) {
        for i in 0..NS {
            self.y[i] = -self.k * self.gap[i].min(0.0) / (self.w2[i] + self.k);
            self.v[i] = 0.0;
        }
        self.zm = [[0.0; 4]; NB];
        self.zs = [[0.0; 4]; NB];
        self.touch = [true; NS];
        self.env = [0.0; NS];
        self.xz = 0.0;
        self.act = 0.0;
    }

    fn run(&mut self, n: usize, bands: &Bands, x: &[f64; CH], mid: &mut [f64; CH], side: &mut [f64; CH]) {
        let peak = x[..n].iter().fold(0.0f64, |a, b| a.max(b.abs()));
        if peak < 1e-9 && self.act < 1e-9 {
            if self.act > 0.0 {
                self.reset();
            }
            return;
        }
        let dt = 1.0 / self.fs;
        let mut cm = [0.0; CH];
        let mut cs = [0.0; CH];
        let mut z = self.noise;
        let mut act = self.act * 0.98;
        for i in 0..n {
            let mut p = 0.0;
            let mut tick = 0.0;
            let vx = (x[i] - self.xz) * self.fs;
            self.xz = x[i];
            for j in 0..NS {
                let d = x[i] - self.y[j] - self.gap[j];
                let c = d > 0.0;
                if c && !self.touch[j] {
                    // landing after a flight: approach speed, compressed by the coils
                    let k = (((vx - self.v[j]).max(0.0)) * (1.0 / 300.0)).powf(0.7);
                    self.env[j] = (self.env[j] * self.env[j] + k * k).sqrt();
                    tick += k;
                }
                self.touch[j] = c;
                let w = self.w2[j].sqrt();
                let a = -self.w2[j] * self.y[j] - 0.5 * w * self.v[j] + self.k * d.max(0.0);
                self.v[j] += a * dt;
                self.y[j] += self.v[j] * dt;
                self.env[j] *= self.edec;
                p += self.env[j];
            }
            z ^= z << 13;
            z ^= z >> 7;
            z ^= z << 17;
            let n1 = (z as u32 as i32) as f64 * (1.7320508 / 2147483648.0);
            let n2 = ((z >> 32) as u32 as i32) as f64 * (1.7320508 / 2147483648.0);
            cm[i] = p * self.rough * n1 + (1.0 - self.rough) * tick * 8.0;
            cs[i] = p * self.rough * n2;
            act = act.max(p);
        }
        self.noise = z;
        self.act = act;
        for b in 0..NB {
            let (b0, a1, a2) = (bands.b0[b], bands.a1[b], bands.a2[b]);
            // normalised like the field: g = rms level for unit white carrier
            let g = self.g[b] * bands.norm[b];
            let gs = g * self.width;
            let (mut zm, mut zs) = (self.zm[b], self.zs[b]);
            for i in 0..n {
                mid[i] += g * bp2(b0, a1, a2, &mut zm, cm[i]);
                side[i] += gs * bp2(b0, a1, a2, &mut zs, cs[i]);
            }
            self.zm[b] = zm;
            self.zs[b] = zs;
        }
    }
}

/// Room microphones: 8-line feedback delay network with three-band decay.
struct Room {
    buf: [Vec<f64>; 8],
    pos: [usize; 8],
    lo: [f64; 8],
    hi: [f64; 8],
    g: [[f64; 3]; 8],
    al: f64,
    ah: f64,
    pre: Vec<[f64; 2]>,
    ppos: usize,
    ap: [Vec<f64>; 2],
    apos: [usize; 2],
    fs: f64,
}

const ROOM_LEN: [usize; 8] = [1123, 1327, 1559, 1801, 2053, 2311, 2671, 3089];

impl Room {
    fn new(fs: f64, predelay_ms: f64) -> Self {
        let sc = fs / 48_000.0;
        Self {
            buf: std::array::from_fn(|i| vec![0.0; ((ROOM_LEN[i] as f64 * sc) as usize).max(8)]),
            pos: [0; 8],
            lo: [0.0; 8],
            hi: [0.0; 8],
            g: [[0.0; 3]; 8],
            al: 1.0 - (-TAU * 250.0 / fs).exp(),
            ah: 1.0 - (-TAU * 3500.0 / fs).exp(),
            pre: vec![[0.0; 2]; ((predelay_ms * 1e-3 * fs) as usize).max(1)],
            ppos: 0,
            ap: [vec![0.0; (211.0 * sc) as usize + 1], vec![0.0; (347.0 * sc) as usize + 1]],
            apos: [0; 2],
            fs,
        }
    }

    fn set_t60(&mut self, t: [f64; 3]) {
        for i in 0..8 {
            for b in 0..3 {
                self.g[i][b] = 10f64.powf(-3.0 * self.buf[i].len() as f64 / (self.fs * t[b].max(0.05)));
            }
        }
    }

    #[inline]
    fn tick(&mut self, m: f64, s: f64) -> (f64, f64) {
        let d = self.pre[self.ppos];
        self.pre[self.ppos] = [m, s];
        self.ppos = (self.ppos + 1) % self.pre.len();
        let mut x = d[0];
        for k in 0..2 {
            let p = self.apos[k];
            let v = self.ap[k][p];
            let y = v - 0.6 * x;
            self.ap[k][p] = x + 0.6 * y;
            self.apos[k] = (p + 1) % self.ap[k].len();
            x = y;
        }
        let mut o = [0.0; 8];
        for i in 0..8 {
            let v = self.buf[i][self.pos[i]];
            self.lo[i] += self.al * (v - self.lo[i]);
            self.hi[i] += self.ah * (v - self.hi[i]);
            let (lo, hi) = (self.lo[i], v - self.hi[i]);
            o[i] = self.g[i][0] * lo + self.g[i][1] * (v - lo - hi) + self.g[i][2] * hi;
        }
        // Hadamard mixing
        for h in [1usize, 2, 4] {
            let mut i = 0;
            while i < 8 {
                for j in i..i + h {
                    let (a, b) = (o[j], o[j + h]);
                    o[j] = a + b;
                    o[j + h] = a - b;
                }
                i += 2 * h;
            }
        }
        let (mut l, mut r) = (0.0, 0.0);
        for i in 0..8 {
            let inp = if i % 2 == 0 { x + d[1] } else { x - d[1] };
            let w = o[i] * 0.353_553_39 + inp;
            let p = self.pos[i];
            if i % 2 == 0 {
                l += self.buf[i][p];
            } else {
                r += self.buf[i][p];
            }
            self.buf[i][p] = w;
            self.pos[i] = (p + 1) % self.buf[i].len();
        }
        (l * 0.5, r * 0.5)
    }

    fn reset(&mut self) {
        for b in &mut self.buf {
            b.fill(0.0);
        }
        for b in &mut self.ap {
            b.fill(0.0);
        }
        self.pre.fill([0.0; 2]);
        self.lo = [0.0; 8];
        self.hi = [0.0; 8];
    }
}

const NC: usize = 33;
const C_POS: usize = 0;
const C_HAT: usize = 1;
const C_VOL: usize = 2;
const C_KTUNE: usize = 3;
const C_STUNE: usize = 4;
const C_TTUNE: usize = 5;
const C_CTUNE: usize = 6;
const C_RESO: usize = 7;
const C_KDAMP: usize = 8;
const C_SDAMP: usize = 9;
const C_TDAMP: usize = 10;
const C_CDAMP: usize = 11;
const C_BEATER: usize = 12;
const C_TIP: usize = 13;
const C_WEIGHT: usize = 14;
const C_WIRES: usize = 15;
const C_TENSION: usize = 16;
const C_BUZZ: usize = 17;
const C_GLIDE: usize = 18;
const C_HEAD: usize = 19;
const C_THICK: usize = 20;
const C_WASH: usize = 21;
const C_CLOSE: usize = 22;
const C_OH: usize = 23;
const C_ROOM: usize = 24;
const C_RSIZE: usize = 25;
const C_BLEED: usize = 26;
const C_WIDTH: usize = 27;
const C_PAN: usize = 28;
const C_DYN: usize = 29;
const C_GHOST: usize = 30;
const C_HUMAN: usize = 31;
const C_CLICK: usize = 32;

const DEFAULTS: [f64; NC] = [
    0.25, 0.0, 0.8, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 0.5, 0.3, 0.5, 0.5, 0.5, 0.5, 0.8, 0.8,
    0.8, 0.5, 0.0, 0.5, 0.5, 0.5, 0.0, 0.25, 0.5,
];

use ControlGroup::{Excitation as Ex, Mechanics as Me, Performance as Pe, Resonator as Re, Space as Sp, Tuning as Tu};
pub static CONTROLS: &[ControlSpec] = &[
    ControlSpec::new("strike_pos", "Strike position (centre to edge)", Pe, Some(1)),
    ControlSpec::new("hihat_open", "Hi-hat pedal opening", Pe, Some(4)),
    ControlSpec::new("volume", "Volume", Pe, Some(7)),
    ControlSpec::bipolar("kick_tune", "Kick tuning", Tu, Some(20)),
    ControlSpec::bipolar("snare_tune", "Snare tuning", Tu, Some(21)),
    ControlSpec::bipolar("tom_tune", "Tom tuning", Tu, Some(22)),
    ControlSpec::bipolar("cymbal_tune", "Cymbal size (pitch)", Tu, Some(23)),
    ControlSpec::bipolar("reso_tune", "Resonant head tuning (overtone spread)", Tu, Some(24)),
    ControlSpec::bipolar("kick_damp", "Kick damping (pillow)", Re, Some(25)),
    ControlSpec::bipolar("snare_damp", "Snare damping (gel)", Re, Some(26)),
    ControlSpec::bipolar("tom_damp", "Tom damping", Re, Some(71)),
    ControlSpec::bipolar("cymbal_damp", "Cymbal damping (tape)", Re, Some(27)),
    ControlSpec::bipolar("beater", "Kick beater hardness (felt to plastic)", Ex, Some(28)),
    ControlSpec::bipolar("stick_tip", "Stick tip hardness", Ex, Some(29)),
    ControlSpec::bipolar("stick_weight", "Stick weight", Ex, Some(30)),
    ControlSpec::new("snare_wires", "Snare wires (strainer off to on)", Me, Some(31)),
    ControlSpec::bipolar("snare_tension", "Snare wire tension", Me, Some(72)),
    ControlSpec::new("snare_buzz", "Sympathetic snare buzz", Me, Some(85)),
    ControlSpec::bipolar("pitch_glide", "Head tension modulation (pitch glide)", Re, Some(86)),
    ControlSpec::bipolar("head_type", "Head type (coated to clear)", Re, Some(87)),
    ControlSpec::bipolar("cymbal_thickness", "Cymbal thickness", Re, Some(88)),
    ControlSpec::bipolar("cymbal_wash", "Cymbal wash (nonlinear build-up)", Re, Some(89)),
    ControlSpec::new("close_level", "Close microphones", Sp, Some(90)),
    ControlSpec::new("overhead_level", "Overhead microphones", Sp, Some(92)),
    ControlSpec::new("room_level", "Room microphones", Sp, Some(91)),
    ControlSpec::bipolar("room_size", "Room decay", Sp, Some(93)),
    ControlSpec::new("bleed", "Drum bleed into the overheads", Sp, Some(94)),
    ControlSpec::bipolar("width", "Stereo width", Sp, Some(95)),
    ControlSpec::bipolar("pan", "Pan spread", Sp, Some(10)),
    ControlSpec::bipolar("dynamics", "Velocity range", Pe, Some(14)),
    ControlSpec::new("ghost", "Ghost-note response", Pe, Some(15)),
    ControlSpec::new("humanize", "Hit-to-hit scatter", Pe, Some(16)),
    ControlSpec::bipolar("kick_click", "Kick beater click", Ex, Some(17)),
];

pub struct DrumKitSynth {
    fs: f64,
    pub params: DrumKitParams,
    kit: &'static Kit,
    v: [Voice; NV],
    bands: Bands,
    wires: Wires,
    rattle: Wires,
    room: Room,
    ctl: [f64; NC],
    wear: Wear,
    rng: Rng,
    /// Smoothed mix gains: volume, close, overhead, room, bleed, wires, buzz, rattle.
    g: [f64; 8],
    gt: [f64; 8],
    bleed: [[f64; 2]; 128],
    bpos: usize,
    expr: f64,
    a4: f64,
    bend: f64,
    hat_follow: bool,
    wire_g: f64,
    sq_env: f64,
    sq_ph: f64,
    sq_hz: f64,
    sq_level: f64,
}

/// Measured modes for one voice. Pieces that a kit has no capture of, and the two derived kits, are
/// the same body scaled in size: (kit, sound, frequency ratio, decay ratio, level dB).
fn banks_for(preset: DrumKitPreset, i: usize, fs: f64) -> Vec<Bank> {
    let (kit, f, t, d) = match preset {
        DrumKitPreset::StudioMaple => (0, 1.0, 1.0, 0.0),
        DrumKitPreset::MetalPunch => (1, 1.0, 1.0, 0.0),
        DrumKitPreset::ExtremeBlast => (2, 1.0, 1.0, 0.0),
        DrumKitPreset::RockBirch if i <= KICK2 => (0, 0.9, 1.1, 2.0),
        DrumKitPreset::RockBirch if i < HAT => (0, 0.92, 1.15, 1.0),
        DrumKitPreset::RockBirch => (0, 0.95, 1.1, 0.5),
        DrumKitPreset::JazzBop if i <= KICK2 => (0, 1.4, 1.6, -3.0),
        DrumKitPreset::JazzBop if i < HAT => (0, 1.2, 1.4, -1.0),
        DrumKitPreset::JazzBop => (0, 0.9, 0.9, -2.0),
    };
    let d = d - 20.0 * OUT_GAIN.log10();
    let get = |s: usize, r: f64| Bank::load(crate::modal_bank::DRUMS, kit, s, f * r, t, d, fs);
    let one = |s: usize| get(s, 1.0).into_iter().next();
    if i == HAT {
        return [HAT_CLOSED, HAT_CHICK, HAT_HALF, HAT_OPEN].iter().filter_map(|&s| one(s)).collect();
    }
    let snd = if i < HAT { i } else { i + 3 };
    let own = get(snd, 1.0);
    if !own.is_empty() {
        return own;
    }
    match i {
        KICK2 => get(KICK, 0.94),
        7 => get(8, 0.922), // tom 45 from tom 47
        9 => get(8, 1.041), // tom 48 from tom 47
        _ => Vec::new(),
    }
}

impl DrumKitSynth {
    pub fn new(preset: DrumKitPreset, fs: f64, seed: u64) -> Self {
        let kit = preset.kit();
        let t0 = Trim {
            tune: 1.0,
            stretch: 1.0,
            t60: 1.0,
            t60_tilt: 1.0,
            field_t60: 1.0,
            contact: 1.0,
            glide: 1.0,
            dyn_scale: 1.0,
            ghost: 0.0,
            field_db: 0.0,
            field_tilt: 0.0,
            casc: 1.0,
            scatter: 0.25,
            width: 1.0,
            pan: 1.0,
            detune: 0.0,
            dent: 0.0,
            split: 0.0,
            crack: 0.0,
            floor_open: 0.0,
            seed: 1,
        };
        let mut s = Self {
            fs,
            params: DrumKitParams::for_preset(preset),
            kit,
            v: std::array::from_fn(|i| Voice::new(&kit.p[i], i, fs, seed.wrapping_mul(0x9E37_79B9).wrapping_add(i as u64 * 7919), t0)),
            bands: Bands::new(fs),
            wires: Wires::new(fs, seed ^ 0x5A5A),
            rattle: Wires::new(fs, seed ^ 0xA5A5),
            room: Room::new(fs, kit.room[4] as f64),
            ctl: DEFAULTS,
            wear: Wear::default(),
            rng: Rng::new(seed),
            g: [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0],
            gt: [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0],
            bleed: [[0.0; 2]; 128],
            bpos: 0,
            expr: 1.0,
            a4: 440.0,
            bend: 1.0,
            hat_follow: false,
            wire_g: 1.0,
            sq_env: 0.0,
            sq_ph: 0.0,
            sq_hz: 2000.0,
            sq_level: 0.0,
        };
        s.v[HAT].open = 0.0;
        s.v[HAT].open_tgt = 0.0;
        for i in 0..NV {
            s.v[i].banks = banks_for(preset, i, fs);
            s.v[i].dirty = true;
        }
        s.apply();
        s.g = s.gt;
        s
    }

    /// Map controls and wear onto every voice. Cheap; runs on any control or wear change.
    fn apply(&mut self) {
        let c = self.ctl;
        let w = self.wear;
        let (tu, ex, lo, no, st) = (
            w.level(WearDomain::Tuning),
            w.level(WearDomain::Exciter),
            w.level(WearDomain::Loss),
            w.level(WearDomain::Noise),
            w.level(WearDomain::Structure),
        );
        let bi = |x: f64| 2.0 * (x - 0.5);
        let kit_tune = self.a4 / 440.0 * self.bend;
        for i in 0..NV {
            let drum = i < HAT;
            let kick = i == KICK || i == KICK2;
            let snare = (SNARE..=STICK).contains(&i);
            let (tune_c, damp_c) = if kick {
                (C_KTUNE, C_KDAMP)
            } else if snare {
                (C_STUNE, C_SDAMP)
            } else if drum {
                (C_TTUNE, C_TDAMP)
            } else {
                (C_CTUNE, C_CDAMP)
            };
            let cym = !drum;
            let mut t = self.v[i].tr;
            t.seed = w.seed;
            let part = |salt: u32| w.part(i as u32, salt);
            t.tune = 2f64.powf(bi(c[tune_c]) * if cym { 4.0 } else { 6.0 } / 12.0)
                * if drum { kit_tune * 2f64.powf(tu * 0.9 * part(1) / 12.0) } else { 2f64.powf(tu * 0.15 * part(1) / 12.0) };
            t.stretch = if drum { 2f64.powf(bi(c[C_RESO]) * 0.3) } else { 1.0 };
            t.t60 = 4f64.powf(-bi(c[damp_c]))
                * if cym { 2f64.powf(0.75 * bi(c[C_THICK])) } else { 1.0 }
                * (1.0 - lo * if drum { 0.45 + 0.25 * part(6).abs() } else { 0.3 });
            t.t60_tilt = if drum { 2f64.powf(0.4 * bi(c[C_HEAD])) * (1.0 - 0.3 * lo) } else { 1.0 };
            t.field_t60 = if cym { 4f64.powf(-bi(c[C_CDAMP])) * 2f64.powf(0.75 * bi(c[C_THICK])) * (1.0 - 0.3 * lo) } else { 1.0 };
            t.contact = if kick { 4f64.powf(-bi(c[C_BEATER])) / (1.0 + 0.8 * ex) } else { 4f64.powf(-bi(c[C_TIP])) * (1.0 + 1.2 * ex) }
                * 2f64.powf(0.3 * bi(c[C_WEIGHT]));
            t.glide = 2.0 * c[C_GLIDE];
            t.dyn_scale = 2.0 * c[C_DYN];
            t.ghost = 12.0 * c[C_GHOST];
            t.field_db = 2.0 * bi(c[C_WEIGHT])
                + if kick { 6.0 * bi(c[C_BEATER]) + 12.0 * bi(c[C_CLICK]) + 4.0 * ex } else { 0.0 }
                + if cym { 4.0 * bi(c[C_WASH]) - 3.0 * bi(c[C_THICK]) } else { 0.0 };
            t.field_tilt = if kick { 0.0 } else { 1.0 * bi(c[C_TIP]) - 0.5 * bi(c[C_WEIGHT]) - 0.8 * ex } - if cym { 1.0 * bi(c[C_THICK]) } else { 0.0 };
            t.casc = if cym { 4f64.powf(-bi(c[C_WASH])) } else { 1.0 };
            t.scatter = c[C_HUMAN] + 0.6 * ex;
            t.width = 2.0 * c[C_WIDTH];
            t.pan = 2.0 * c[C_PAN];
            t.detune = if drum { tu } else { 0.0 };
            t.dent = if drum { st } else { 0.0 };
            t.split = if drum { (tu + 0.5 * st).min(1.0) } else { 0.0 };
            // cracks are localized: some cymbals fail first
            t.crack = if cym { (0.25 * st + 0.75 * w.fault(i as u32, 7, WearDomain::Structure, 0.9)).min(1.0) } else { 0.0 };
            if cym && t.crack > 0.0 {
                t.t60 *= 1.0 - 0.6 * t.crack;
                t.field_t60 *= 1.0 - 0.5 * t.crack;
            }
            t.floor_open = 0.12 * no;
            self.v[i].tr = t;
            self.v[i].dirty = true;
        }
        let sn = &self.kit.p[SNARE];
        let tens = bi(c[C_TENSION]);
        let mut wire_db = sn.alt_db;
        if let Some(b) = self.v[SNARE].banks.last() {
            wire_db.iter_mut().zip(b.rest).for_each(|(w, r)| *w += r);
        }
        self.wires.set(
            sn.aux[0] as f64 * (1.0 + 2.0 * lo) * 2f64.powf(-tens),
            0.5 * tens - 0.6 * lo,
            sn.aux[1] as f64 * 2f64.powf(0.5 * tens - 0.4 * lo),
            &wire_db,
            0.0,
            1.5 * tens - 2.0 * lo,
        );
        self.wires.width = sn.width as f64 * 2.0 * c[C_WIDTH];
        let mut rattle_db = [0f32; NB];
        for (b, x) in rattle_db.iter_mut().enumerate() {
            // loose-hardware clatter sits around 1-5 kHz
            *x = (-38.0 - 9.0 * (band_hz(b) / 2500.0).log2().powi(2)) as f32;
        }
        self.rattle.set(0.12, -0.3, 900.0, &rattle_db, 0.0, 0.0);
        self.rattle.width = 1.0;
        let sq = |x: f64| x * x;
        self.gt = [
            sq(c[C_VOL] / 0.8) * self.expr,
            sq(c[C_CLOSE] / 0.8),
            sq(c[C_OH] / 0.8),
            sq(c[C_ROOM] / 0.8) * db(self.kit.room[3] as f64),
            0.7 * c[C_BLEED],
            sq(c[C_WIRES]),
            (c[C_BUZZ] / 0.3).powi(5) * sn.aux[2] as f64,
            sq(no) * 0.5,
        ];
        let rs = 4f64.powf(bi(c[C_RSIZE]));
        self.room.set_t60([self.kit.room[0] as f64 * rs, self.kit.room[1] as f64 * rs, self.kit.room[2] as f64 * rs]);
        self.sq_level = (no - 0.2).max(0.0) * 0.012;
        self.params.strike_pos = c[C_POS];
        self.params.hihat_open = c[C_HAT];
    }

    fn hit(&mut self, i: usize, vel: f64, h: Hit) {
        let v = &mut self.v[i];
        v.choke = 0.0;
        v.queue(Hit { vel: vel as f32, ..h });
    }

    fn hat_open_for(&self, cc4: f64) -> f64 {
        let lo = self.kit.p[HAT].aux[3] as f64;
        lo + (1.0 - lo) * cc4
    }

    pub fn note_on(&mut self, note: u8, velocity: u8) {
        if velocity == 0 {
            return;
        }
        let vel = ((velocity as f64 - 1.0) / 126.0).clamp(0.0, 1.0);
        let h = Hit { pos: -1.0, ..Hit::default() };
        let pos = Hit { pos: (0.05 + 0.6 * self.ctl[C_POS]) as f32, ..h };
        match note {
            35 => {
                self.hit(KICK2, vel, h);
                self.squeak();
            }
            36 => {
                self.hit(KICK, vel, h);
                self.squeak();
            }
            37 => {
                self.hit(STICK, vel, h);
                self.hit(SNARE, vel, Hit { gain_db: self.kit.p[STICK].aux[0], bank: 1, ..h });
            }
            38 => self.hit(SNARE, vel, pos),
            39 => self.hit(SNARE, vel, Hit { pos: 0.85, gain_db: -2.0, ..h }),
            40 => {
                self.hit(RIM, vel, h);
                self.hit(SNARE, vel, Hit { gain_db: self.kit.p[RIM].aux[0], pos: 0.6, bank: 1, ..h });
            }
            41 | 43 | 45 | 47 | 48 | 50 => {
                let i = TOM0 + [0, 0, 1, 1, 2, 2, 3, 4, 4, 5][(note - 41) as usize];
                self.hit(i, vel, pos);
            }
            42 => {
                self.hat_follow = false;
                self.v[HAT].open_tgt = 0.0;
                self.hit(HAT, vel, h);
            }
            44 => {
                self.hat_follow = false;
                // the cymbals bounce off each other before the foot settles
                self.v[HAT].open_tgt = self.kit.p[HAT].aux[4] as f64;
                // first touch of the edges, then the clap
                self.hit(HAT, vel, Hit { tbl: 2, gain_db: -16.0, bank: 2, ..h });
                self.hit(HAT, vel, Hit { tbl: 2, lag: self.kit.p[HAT].aux[6].max(0.0), bank: 1, ..h });
            }
            46 => {
                self.hat_follow = true;
                self.v[HAT].open_tgt = self.hat_open_for(self.ctl[C_HAT]);
                self.hit(HAT, vel, h);
            }
            54 => {
                self.hat_follow = true;
                self.v[HAT].open_tgt = 1.0;
                self.hit(HAT, vel, Hit { tbl: 2, gain_db: 3.0, lag: self.kit.p[HAT].aux[6].max(0.0), ..h });
            }
            49 => self.hit(CRASH1, vel, h),
            57 => self.hit(CRASH2, vel, h),
            51 => self.hit(RIDE, vel, h),
            59 => self.hit(RIDE, vel, Hit { tilt: 0.5, gain_db: 1.0, ..h }),
            56 => self.hit(RIDE, vel, Hit { tilt: 1.0, gain_db: 4.0, mode_db: 3.0, ..h }),
            53 => self.hit(BELL, vel, h),
            52 => self.hit(CHINA, vel, h),
            55 => self.hit(SPLASH, vel, h),
            58 => {
                for i in [CRASH1, CRASH2, SPLASH, CHINA] {
                    self.v[i].choke = 1.0;
                }
            }
            _ => {}
        }
    }

    fn squeak(&mut self) {
        if self.sq_level > 0.0 {
            self.sq_env = self.sq_level * (0.4 + 0.6 * self.rng.next_unipolar());
            self.sq_hz = 1700.0 + 500.0 * self.wear.part(900, 1);
        }
    }

    pub fn note_off(&mut self, _note: u8) {
        // drums ring out; cymbals are choked by pressure, CC4 or note 58
    }

    pub fn control_change(&mut self, cc: u8, value: u8) {
        let v = (value as f64 / 127.0).clamp(0.0, 1.0);
        match cc {
            11 => {
                self.expr = v * v;
                self.apply();
            }
            120 | 123 => self.panic(),
            _ => {
                if let Some(i) = CONTROLS.iter().position(|c| c.cc == Some(cc)) {
                    self.set_index(i, v);
                }
            }
        }
    }

    fn set_index(&mut self, i: usize, v: f64) {
        self.ctl[i] = v.clamp(0.0, 1.0);
        if i == C_HAT && self.hat_follow {
            self.v[HAT].open_tgt = self.hat_open_for(self.ctl[C_HAT]);
        }
        self.apply();
    }

    fn choke(&mut self, i: usize, v: f64) {
        if (CRASH1..NV).contains(&i) {
            self.v[i].choke = if v > 0.02 { v.min(1.0) } else { 0.0 };
        }
    }

    fn voice_for(note: u8) -> Option<usize> {
        Some(match note {
            35 => KICK2,
            36 => KICK,
            37 => STICK,
            38..=40 => SNARE,
            41 | 43 | 45 | 47 | 48 | 50 => TOM0 + [0, 0, 1, 1, 2, 2, 3, 4, 4, 5][(note - 41) as usize],
            42 | 44 | 46 | 54 => HAT,
            49 => CRASH1,
            57 => CRASH2,
            51 | 56 | 59 => RIDE,
            53 => BELL,
            52 => CHINA,
            55 => SPLASH,
            _ => return None,
        })
    }

    pub fn panic(&mut self) {
        for v in &mut self.v {
            v.reset();
        }
        self.wires.reset();
        self.rattle.reset();
        self.room.reset();
        self.bleed = [[0.0; 2]; 128];
        self.sq_env = 0.0;
    }

    /// Adds nothing: overwrites both buffers.
    pub fn render_stereo(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let len = out_l.len().min(out_r.len());
        let mut pos = 0;
        let smooth = 1.0 - (-1.0 / (0.006 * self.fs)).exp();
        let bank_room = (self.ctl[C_ROOM] / DEFAULTS[C_ROOM] - 1.0).max(0.0) * 4.0;
        let bleed_d = ((0.0021 * self.fs) as usize).min(127);
        while pos < len {
            let mut n = (len - pos).min(CH);
            for v in &self.v {
                if v.active {
                    n = n.min(v.next_wait().max(1));
                }
            }
            let (mut cl, mut cr, mut ol, mut or) = ([0.0; CH], [0.0; CH], [0.0; CH], [0.0; CH]);
            let (mut rm, mut rs) = ([0.0; CH], [0.0; CH]);
            let (mut head, mut symp) = ([0.0; CH], [0.0; CH]);
            for i in 0..NV {
                if !self.v[i].active {
                    continue;
                }
                let (mut mid, mut side, mut xh) = ([0.0; CH], [0.0; CH], [0.0; CH]);
                let v = &mut self.v[i];
                let mut lr = [[0.0; CH]; 2];
                v.run(n, &self.bands, &mut self.rng, &mut mid, &mut side, &mut xh, &mut lr);
                if !v.banks.is_empty() {
                    let (w, p) = (v.tr.width, 0.5 * v.sp.pan_db as f64 * (v.tr.pan - 1.0));
                    let (pl, pr) = (db(p), db(-p));
                    for k in 0..n {
                        // the captures already hold their own room; the send only adds what is dialled in on top
                        let (m, s) = (0.5 * (lr[0][k] + lr[1][k]), 0.5 * w * (lr[0][k] - lr[1][k]));
                        let (a, b) = ((m + s) * pl, (m - s) * pr);
                        if i < HAT {
                            cl[k] += a;
                            cr[k] += b;
                        } else {
                            ol[k] += a;
                            or[k] += b;
                        }
                        rm[k] += m * v.send * bank_room;
                        rs[k] += s * v.send * bank_room;
                    }
                }
                let (gl, gr, send, xr) = (v.gl, v.gr, v.send, 1.0 / v.xref);
                let drum = i < HAT;
                for k in 0..n {
                    if drum {
                        cl[k] += mid[k] * gl;
                        cr[k] += mid[k] * gr;
                        ol[k] += side[k];
                        or[k] -= side[k];
                    } else {
                        ol[k] += mid[k] * gl + side[k];
                        or[k] += mid[k] * gr - side[k];
                    }
                    rm[k] += mid[k] * send;
                    rs[k] += side[k] * send;
                }
                if i == SNARE {
                    for k in 0..n {
                        head[k] += xh[k] * xr;
                    }
                } else if drum && i != RIM && i != STICK {
                    for k in 0..n {
                        symp[k] += xh[k] * xr;
                    }
                }
            }
            // snare wires against the resonant head, plus what the kick and toms push through the air
            let (mut wm, mut ws, mut x) = ([0.0; CH], [0.0; CH], [0.0; CH]);
            for k in 0..n {
                x[k] = head[k] + self.g[6] * symp[k];
            }
            self.wires.run(n, &self.bands, &x, &mut wm, &mut ws);
            let (gl, gr, send) = (self.v[SNARE].gl, self.v[SNARE].gr, self.v[SNARE].send);
            // a weak stroke lifts only part of each strand off the head
            let (ax, u) = (&self.kit.p[SNARE].aux, self.v[SNARE].last_u);
            let (w85, w35) = (ax[3] as f64, ax[5] as f64);
            let wire_t = db(if u >= 0.667 { w85 * (1.0 - u) / 0.333 } else { w85 + (w35 - w85) * (0.667 - u) / 0.397 }.clamp(-70.0, 12.0));
            if self.gt[7] > 0.0 || self.g[7] > 1e-6 {
                let (mut qm, mut qs) = ([0.0; CH], [0.0; CH]);
                for k in 0..n {
                    x[k] = head[k] + symp[k];
                }
                self.rattle.run(n, &self.bands, &x, &mut qm, &mut qs);
                for k in 0..n {
                    ol[k] += self.g[7] * (qm[k] + qs[k]);
                    or[k] += self.g[7] * (qm[k] - qs[k]);
                }
            }
            for k in 0..n {
                for j in 0..8 {
                    self.g[j] += (self.gt[j] - self.g[j]) * smooth;
                }
                self.wire_g += (wire_t - self.wire_g) * smooth;
                let (m, s) = (wm[k] * self.g[5] * self.wire_g, ws[k] * self.g[5] * self.wire_g);
                let (mut c_l, mut c_r) = (cl[k] + m * gl, cr[k] + m * gr);
                if self.sq_env > 1e-7 {
                    self.sq_env *= 1.0 - 1.0 / (0.03 * self.fs);
                    self.sq_hz *= 1.0 + 6.0 / self.fs;
                    self.sq_ph += TAU * self.sq_hz / self.fs;
                    let q = self.sq_env * (self.sq_ph + 1.5 * (0.5 * self.sq_ph).sin()).sin();
                    c_l += q;
                    c_r += q;
                }
                let d = self.bleed[(self.bpos + 128 - bleed_d) & 127];
                self.bleed[self.bpos] = [c_l, c_r];
                self.bpos = (self.bpos + 1) & 127;
                let o_l = ol[k] + s + self.g[4] * d[0];
                let o_r = or[k] - s + self.g[4] * d[1];
                let (r_l, r_r) = self.room.tick(rm[k] + m * send, rs[k] + s * send);
                let l = self.g[0] * (self.g[1] * c_l + self.g[2] * o_l + self.g[3] * r_l);
                let r = self.g[0] * (self.g[1] * c_r + self.g[2] * o_r + self.g[3] * r_r);
                out_l[pos + k] = soft_limit((l * OUT_GAIN) as f32);
                out_r[pos + k] = soft_limit((r * OUT_GAIN) as f32);
            }
            pos += n;
        }
    }
}

/// Make-up gain: the reference captures peak around -14 dBFS.
const OUT_GAIN: f64 = 2.8;
#[inline]
fn soft_limit(x: f32) -> f32 {
    let ax = x.abs();
    if ax <= 0.85 {
        x
    } else {
        x.signum() * (0.85 + 0.14 * ((ax - 0.85) / 0.14).tanh())
    }
}

impl PmsInstrument for DrumKitSynth {
    fn note_on(&mut self, note: u8, velocity: u8) {
        DrumKitSynth::note_on(self, note, velocity);
    }
    fn note_off(&mut self, note: u8) {
        DrumKitSynth::note_off(self, note);
    }
    fn control_change(&mut self, cc: u8, value: u8) {
        DrumKitSynth::control_change(self, cc, value);
    }
    /// Bends the drum tuning (a hand or elbow pressing the head): +-2 semitones.
    fn pitch_bend(&mut self, value_14bit: u16) {
        self.bend = 2f64.powf((value_14bit as f64 - 8192.0) / 8192.0 * 2.0 / 12.0);
        self.apply();
    }
    /// A hand on the cymbals: chokes every cymbal.
    fn channel_pressure(&mut self, v: f64) {
        for i in CRASH1..NV {
            self.choke(i, v);
        }
    }
    /// Choke one cymbal.
    fn poly_pressure(&mut self, note: u8, v: f64) {
        if let Some(i) = Self::voice_for(note) {
            self.choke(i, v);
        }
    }
    fn note_bend(&mut self, note: u8, semitones: f64) {
        if let Some(i) = Self::voice_for(note) {
            self.v[i].bend = 2f64.powf(semitones.clamp(-12.0, 12.0) / 12.0);
            self.v[i].dirty = true;
        }
    }
    /// Per-note timbre = where the stick lands.
    fn note_timbre(&mut self, _note: u8, v: f64) {
        self.set_index(C_POS, v);
    }
    fn controls(&self) -> &'static [ControlSpec] {
        CONTROLS
    }
    fn set_control(&mut self, id: &str, norm: f64) -> bool {
        match CONTROLS.iter().position(|c| c.id == id) {
            Some(i) => {
                self.set_index(i, norm);
                true
            }
            None => false,
        }
    }
    fn get_control(&self, id: &str) -> Option<f64> {
        CONTROLS.iter().position(|c| c.id == id).map(|i| self.ctl[i])
    }
    fn set_wear(&mut self, wear: Wear) {
        self.wear = wear;
        self.apply();
    }
    fn wear(&self) -> Wear {
        self.wear
    }
    fn set_tuning_hz(&mut self, a4: f64) {
        self.a4 = a4.clamp(300.0, 600.0);
        self.apply();
    }
    fn set_micro_tuning(&mut self, _cents: [f64; 12]) {}
    fn panic(&mut self) {
        DrumKitSynth::panic(self);
    }
    fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        self.render_stereo(out_l, out_r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 48_000.0;
    const KITS: [DrumKitPreset; 5] = [
        DrumKitPreset::StudioMaple,
        DrumKitPreset::RockBirch,
        DrumKitPreset::MetalPunch,
        DrumKitPreset::JazzBop,
        DrumKitPreset::ExtremeBlast,
    ];

    fn render(dk: &mut DrumKitSynth, n: usize) -> Vec<f32> {
        let (mut l, mut r) = (vec![0f32; n], vec![0f32; n]);
        let mut pos = 0;
        while pos < n {
            let e = (pos + 48).min(n);
            dk.render_stereo(&mut l[pos..e], &mut r[pos..e]);
            pos = e;
        }
        assert!(l.iter().chain(&r).all(|x| x.is_finite() && x.abs() <= 1.0));
        l.iter().zip(&r).map(|(a, b)| 0.5 * (a + b)).collect()
    }

    fn rms(x: &[f32]) -> f64 {
        (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len().max(1) as f64).sqrt()
    }

    /// The bench's click criterion: an isolated step far above the local slope.
    fn clicks(m: &[f32]) -> usize {
        let d: Vec<f64> = m.windows(2).map(|w| (w[1] - w[0]).abs() as f64).collect();
        let mut acc = vec![0.0; d.len() + 1];
        for i in 0..d.len() {
            acc[i + 1] = acc[i] + d[i];
        }
        let (mut n, mut last) = (0, 0usize);
        for i in 240..d.len().saturating_sub(241) {
            let e = (acc[i + 240] - acc[i - 240]) / 480.0;
            let dd = (m[i + 2] as f64 - 2.0 * m[i + 1] as f64 + m[i] as f64).abs();
            if d[i] > 25.0 * e && d[i] > 0.02 && dd > 0.02 && (n == 0 || i - last > 240) {
                n += 1;
                last = i;
            }
        }
        n
    }

    fn groove(dk: &mut DrumKitSynth) -> Vec<f32> {
        let mut out = Vec::new();
        for &(note, vel) in &[(36u8, 110u8), (38, 100), (46, 100), (49, 110), (47, 100), (51, 100)] {
            dk.note_on(note, vel);
            out.extend(render(dk, 6000));
        }
        out
    }

    #[test]
    fn every_note_speaks_cleanly_at_all_dynamics() {
        for kit in KITS {
            for note in 35u8..=59 {
                for vel in [20u8, 85, 127] {
                    let mut dk = DrumKitSynth::new(kit, FS, 7);
                    dk.note_on(note, vel);
                    let m = render(&mut dk, 24_000);
                    if note != 58 {
                        assert!(rms(&m[..12_000]) > 2e-5, "{kit:?} note {note} vel {vel} is silent");
                    }
                    assert_eq!(clicks(&m), 0, "{kit:?} note {note} vel {vel} clicks");
                    // and it dies away: no runaway
                    let tail = render(&mut dk, 480_000);
                    assert!(rms(&tail[432_000..]) < 1e-3, "{kit:?} note {note} never decays");
                }
            }
        }
    }

    #[test]
    fn louder_hits_are_louder_and_drums_are_in_tune() {
        for kit in KITS {
            let level = |vel: u8| {
                let mut dk = DrumKitSynth::new(kit, FS, 3);
                dk.set_control("humanize", 0.0);
                dk.note_on(38, vel);
                rms(&render(&mut dk, 9_600))
            };
            assert!(level(30) < level(80) && level(80) < level(127), "{kit:?} snare velocity is not monotonic");
            // the tom fundamental sits where its table says, and tom_tune moves it by the stated interval
            let peak = |tune: f64| {
                let mut dk = DrumKitSynth::new(kit, FS, 3);
                dk.set_control("tom_tune", tune);
                dk.set_control("humanize", 0.0);
                dk.note_on(43, 100);
                let m = render(&mut dk, 48_000);
                let f0 = kit.kit().p[TOM0 + 1].modes[0].0 as f64 * 2f64.powf((tune - 0.5) * 12.0 / 12.0);
                let mut best = (0.0, 0.0);
                let mut f = 0.8 * f0;
                while f < 1.25 * f0 {
                    let (mut re, mut im) = (0.0, 0.0);
                    for (i, x) in m.iter().enumerate().skip(4_800) {
                        let ph = TAU * f * i as f64 / FS;
                        re += *x as f64 * ph.cos();
                        im += *x as f64 * ph.sin();
                    }
                    if re * re + im * im > best.1 {
                        best = (f, re * re + im * im);
                    }
                    f *= 1.001;
                }
                1200.0 * (best.0 / f0).log2()
            };
            // the head glides and splits into close modes, so the strongest line may sit up to a
            // semitone from the table's single fundamental; a retune must move it exactly
            let (a, b) = (peak(0.5), peak(0.75));
            assert!(a.abs() < 100.0, "{kit:?} tom off by {a} cents");
            assert!((b - a).abs() < 8.0, "{kit:?} retuned tom off by {} cents", b - a);
        }
    }

    #[test]
    fn controls_round_trip_and_all_do_something() {
        let mut dk = DrumKitSynth::new(DrumKitPreset::StudioMaple, FS, 11);
        let base = groove(&mut dk);
        assert!(CONTROLS.len() >= 30);
        for c in CONTROLS {
            let mut a = DrumKitSynth::new(DrumKitPreset::StudioMaple, FS, 11);
            let v = a.get_control(c.id).unwrap();
            assert!(a.set_control(c.id, v));
            assert_eq!(a.get_control(c.id).unwrap(), v);
            assert!(groove(&mut a) == base, "{}: default position changes the sound", c.id);
            let mut differs = false;
            for x in [0.0, 1.0] {
                let mut b = DrumKitSynth::new(DrumKitPreset::StudioMaple, FS, 11);
                b.set_control(c.id, x);
                differs |= groove(&mut b) != base;
            }
            assert!(differs, "{} is inert", c.id);
            // sweeping it while the kit rings is click-free
            let mut d = DrumKitSynth::new(DrumKitPreset::StudioMaple, FS, 11);
            let mut m = Vec::new();
            for &(note, vel) in &[(36u8, 110u8), (38, 100), (46, 100), (49, 110), (47, 100), (51, 100)] {
                d.note_on(note, vel);
                for k in 0..10 {
                    d.set_control(c.id, ((m.len() / 960 + k) % 21) as f64 / 20.0);
                    m.extend(render(&mut d, 960));
                }
            }
            if c.id != "volume" {
                assert_eq!(clicks(&m), 0, "{} clicks when swept", c.id);
            }
        }
        assert!(!dk.set_control("nope", 0.5));
        // the CC map the reference clips use
        dk.control_change(1, 127);
        dk.control_change(4, 64);
        assert!((dk.get_control("strike_pos").unwrap() - 1.0).abs() < 1e-9);
        assert!((dk.get_control("hihat_open").unwrap() - 64.0 / 127.0).abs() < 1e-9);
    }

    #[test]
    fn wear_is_exact_at_zero_deterministic_and_survivable() {
        for kit in KITS {
            let play = |w: Option<Wear>| {
                let mut dk = DrumKitSynth::new(kit, FS, 5);
                if let Some(w) = w {
                    dk.set_wear(w);
                }
                groove(&mut dk)
            };
            let mint = play(None);
            assert!(mint == play(Some(Wear::new(0.0, 99))), "{kit:?}: wear 0 is not bit-identical");
            for amount in [0.3, 0.6, 1.0] {
                let a = play(Some(Wear::new(amount, 4)));
                assert!(a != mint, "{kit:?}: wear {amount} does nothing");
                assert!(a == play(Some(Wear::new(amount, 4))), "{kit:?}: wear is not deterministic");
                assert!(a != play(Some(Wear::new(amount, 5))), "{kit:?}: wear ignores the seed");
                assert!(rms(&a) > 0.1 * rms(&mint), "{kit:?}: wear {amount} kills the kit");
                assert_eq!(clicks(&a), 0, "{kit:?}: wear {amount} clicks");
            }
            // moving wear while the kit rings is click-free
            let mut dk = DrumKitSynth::new(kit, FS, 5);
            let mut m = Vec::new();
            for &(note, vel) in &[(36u8, 110u8), (38, 100), (46, 100), (49, 110)] {
                dk.note_on(note, vel);
                for k in 0..10 {
                    dk.set_wear(Wear::new(((m.len() / 960 + k) % 11) as f64 / 10.0, 4));
                    m.extend(render(&mut dk, 960));
                }
            }
            assert_eq!(clicks(&m), 0, "{kit:?}: live wear clicks");
        }
    }

    #[test]
    fn chokes_and_hihat_pedal_shorten_the_ring() {
        for kit in KITS {
            let tail = |f: &dyn Fn(&mut DrumKitSynth)| {
                let mut dk = DrumKitSynth::new(kit, FS, 9);
                f(&mut dk);
                render(&mut dk, 9_600);
                rms(&render(&mut dk, 9_600))
            };
            let open = tail(&|d| {
                d.note_on(49, 110);
                render(d, 4_800);
            });
            let poly = tail(&|d| {
                d.note_on(49, 110);
                render(d, 4_800);
                d.poly_pressure(49, 1.0);
            });
            let n58 = tail(&|d| {
                d.note_on(49, 110);
                render(d, 4_800);
                d.note_on(58, 100);
            });
            assert!(poly < 0.25 * open && n58 < 0.25 * open, "{kit:?}: crash choke {open} {poly} {n58}");
            let hat = |cc_after: Option<u8>| {
                tail(&|d| {
                    d.control_change(4, 127);
                    d.note_on(46, 105);
                    render(d, 4_800);
                    if let Some(v) = cc_after {
                        d.control_change(4, v);
                        d.note_on(44, 60);
                    }
                })
            };
            assert!(hat(Some(0)) < 0.5 * hat(None), "{kit:?}: closing the pedal does not choke the hat");
            // CC4 is continuous: half open rings between closed and open
            let ring = |cc: u8| {
                tail(&|d| {
                    d.control_change(4, cc);
                    d.note_on(46, 105);
                })
            };
            assert!(ring(0) < ring(64) && ring(64) < ring(127), "{kit:?}: CC4 is not monotonic");
        }
    }

    #[test]
    fn extreme_settings_stay_finite() {
        for x in [0.0, 1.0] {
            let mut dk = DrumKitSynth::new(DrumKitPreset::ExtremeBlast, FS, 1);
            for c in CONTROLS {
                if c.id != "volume" {
                    dk.set_control(c.id, x);
                }
            }
            dk.set_wear(Wear::new(1.0, 2));
            dk.pitch_bend(if x > 0.5 { 16383 } else { 0 });
            for k in 0..200u32 {
                dk.note_on(35 + (k * 7 % 25) as u8, 127);
                render(&mut dk, 1_200);
            }
        }
    }
}
