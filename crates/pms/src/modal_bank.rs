//! Measured modal banks: a struck body as up to a few hundred damped modes (every drum and cymbal,
//! and the wooden knock of harps and guitars).
//!
//! The tables are the result of an experimental modal analysis (`tools/drums/modal.py`, `tools/plucked/partials.py`):
//! per mode a frequency, a decay rate and the complex radiation into the left and right
//! microphone, as on a hammer-and-accelerometer bench. There is no recording in it. A strike is a
//! force impulse that adds momentum to all modes at once, so the attack is one coherent event and a
//! second hit lands on a body that is still ringing. Cymbal modes sit in close pairs whose
//! beating gives bronze its shimmer, and whose partial cancellation at t = 0 is the slow
//! energy build-up of a crash.
/// Bands in which the unexplained rest of a sound is described.
pub(crate) const NB: usize = 24;

pub(crate) static DRUMS: &[u8] = include_bytes!("drums_modes.bin");
pub(crate) static KNOCKS: &[u8] = include_bytes!("plucked_knock.bin");
const LANES: usize = 8;

pub(crate) const HAT_CLOSED: usize = 11;
pub(crate) const HAT_CHICK: usize = 12;
pub(crate) const HAT_HALF: usize = 13;
pub(crate) const HAT_OPEN: usize = 14;

/// How a strike and the current controls colour the bank.
#[derive(Clone, Copy)]
pub(crate) struct Colour {
    /// Level re the analysed hit, dB, and brightness coupling per octave re 500 Hz.
    pub level: f64,
    pub beta: f64,
    /// dB per octave re 1 kHz, and extra level above about 1.5 kHz (dB).
    pub tilt: f64,
    pub high: f64,
    /// Hit-to-hit variation 0..1 and its phases.
    pub scatter: f64,
    pub dice: [f64; 6],
}

#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub tune: f64,
    pub t60: f64,
    pub t60_tilt: f64,
    pub detune: f64,
    pub seed: u64,
}

pub(crate) struct Bank {
    fs: f32,
    /// MIDI velocity 0..1 of the analysed hit.
    pub u: f64,
    /// Share of each band that the modes do not explain, dB.
    pub rest: [f32; NB],
    ratio: f64,
    hz: Vec<f32>,
    sig: Vec<f32>,
    amp: [Vec<f32>; 4],
    c: Vec<f32>,
    s: Vec<f32>,
    re: Vec<f32>,
    im: Vec<f32>,
    damp: Vec<f32>,
    pub live: bool,
}

impl Bank {
    /// Banks of `sound` in analysed kit `kit` (one per analysed strength, softest first), scaled in size by `ratio` (frequency) and `life` (decay time).
    pub fn load(data: &[u8], kit: usize, sound: usize, ratio: f64, life: f64, gain_db: f64, fs: f64) -> Vec<Self> {
        let word = |o: usize| [data[o], data[o + 1], data[o + 2], data[o + 3]];
        let int = |o: usize| u32::from_le_bytes(word(o)) as usize;
        let num = |o: usize| f32::from_le_bytes(word(o));
        let (mut o, mut all) = (4, Vec::new());
        for _ in 0..int(0) {
            let (k, s, v, n) = (int(o), int(o + 4), int(o + 8), int(o + 12));
            let body = o + 16 + 4 * NB;
            if (k, s) != (kit, sound) {
                o = body + 24 * n;
                continue;
            }
            let pad = n.div_ceil(LANES) * LANES;
            let col = |c: usize, fill: f32| -> Vec<f32> { (0..pad).map(|i| if i < n { num(body + 24 * i + 4 * c) } else { fill }).collect() };
            let g = 10f32.powf(gain_db as f32 / 20.0);
            let gain = |c: usize| -> Vec<f32> { col(c, 0.0).iter().map(|x| x * g).collect() };
            let mut rest = [0.0; NB];
            for (b, r) in rest.iter_mut().enumerate() {
                *r = num(o + 16 + 4 * b);
            }
            let mut bank = Self {
                fs: fs as f32,
                u: (v as f64 - 1.0) / 126.0,
                rest,
                ratio,
                hz: col(0, 100.0),
                // the first-milliseconds response belongs to the blow, not to the ring
                sig: col(1, 1000.0).iter().map(|&s| s / (life as f32).powf((60.0 / s.max(1.0)).min(1.0))).collect(),
                amp: [gain(2), gain(3), gain(4), gain(5)],
                c: vec![0.0; pad],
                s: vec![0.0; pad],
                re: vec![0.0; pad],
                im: vec![0.0; pad],
                damp: vec![1.0; pad / LANES],
                live: false,
            };
            bank.shape(Shape { tune: 1.0, t60: 1.0, t60_tilt: 1.0, detune: 0.0, seed: 0 }, 0.0);
            all.push(bank);
            o = body + 24 * n;
        }
        all
    }

    /// Frequencies and losses from the controls; `extra` is added damping (hand, pedal) in 1/s.
    pub fn shape(&mut self, sh: Shape, extra: f64) {
        let nyq = 0.48 * self.fs;
        for i in 0..self.hz.len() {
            let f0 = self.hz[i] as f64;
            let ring = (60.0 / (self.sig[i] as f64).max(1.0)).min(1.0);
            let oct = (f0 / 200.0).log2().clamp(-1.0, 6.0);
            // dents and uneven lugs move neighbouring modes together, so pairs stay pairs
            let d = if sh.detune > 0.0 { sh.detune * ((f0.ln() * 9.0 + (sh.seed % 977) as f64).sin() + (f0.ln() * 23.0 + (sh.seed % 613) as f64).sin()) * 0.014 } else { 0.0 };
            let f = (f0 * self.ratio * sh.tune * (1.0 + d)) as f32;
            let sig = self.sig[i] as f64 / (sh.t60 * sh.t60_tilt.powf(oct)).max(0.02).powf(ring) + extra * (0.4 + 0.6 * (f0 / 3000.0).min(2.0));
            let r = if f < nyq { (-sig as f32 / self.fs).exp() } else { 0.0 };
            let w = std::f32::consts::TAU * f.min(nyq) / self.fs;
            self.c[i] = r * w.cos();
            self.s[i] = r * w.sin();
        }
    }

    /// Transfer a blow to every mode. `weight` fades between banks of one piece.
    pub fn strike(&mut self, col: Colour, weight: f64) {
        if weight < 1e-4 {
            return;
        }
        for i in 0..self.hz.len() {
            let f = self.hz[i] as f64;
            let (o5, o1) = ((f / 500.0).max(1e-2).log2(), (f / 1000.0).max(1e-2).log2());
            let mut g = col.level * (1.0 + col.beta * o5).clamp(0.3, 2.5) + col.tilt * o1 + col.high * ((f / 700.0).ln() / 1.5).clamp(0.0, 1.0);
            if col.scatter > 0.0 {
                // the stick never lands on the same spot: a smooth comb over the spectrum, new every time
                let x = f.max(40.0).ln();
                g += col.scatter * (2.2 * (x * 2.3 + col.dice[0]).sin() * col.dice[3] + 2.6 * (x * 5.1 + col.dice[1]).sin() * col.dice[4] + 2.2 * (x * 11.0 + col.dice[2]).sin() * col.dice[5]);
            }
            // low modes of neighbouring strengths move in phase, dense high ones do not
            let w = if f < 400.0 { weight * weight } else { weight };
            let g = (w * 10f64.powf(g.min(18.0) / 20.0)) as f32;
            self.re[i] += g;
        }
        self.damp.fill(1.0);
        self.live = true;
    }

    /// Add n samples to l/r. Modes run in groups that the compiler turns into vector code.
    pub fn run(&mut self, n: usize, l: &mut [f64], r: &mut [f64]) {
        let mut alive = false;
        for b in 0..self.damp.len() {
            if self.damp[b] == 0.0 {
                continue;
            }
            let k = b * LANES;
            let get = |v: &[f32]| -> [f32; LANES] { v[k..k + LANES].try_into().unwrap() };
            let (c, s, mut re, mut im) = (get(&self.c), get(&self.s), get(&self.re), get(&self.im));
            let a = [get(&self.amp[0]), get(&self.amp[1]), get(&self.amp[2]), get(&self.amp[3])];
            for i in 0..n {
                let (mut yl, mut yr) = ([0f32; LANES], [0f32; LANES]);
                for j in 0..LANES {
                    yl[j] = a[0][j] * re[j] - a[1][j] * im[j];
                    yr[j] = a[2][j] * re[j] - a[3][j] * im[j];
                    let t = c[j] * re[j] - s[j] * im[j];
                    im[j] = s[j] * re[j] + c[j] * im[j];
                    re[j] = t;
                }
                l[i] += yl.iter().sum::<f32>() as f64;
                r[i] += yr.iter().sum::<f32>() as f64;
            }
            let mut e = 0f32;
            for j in 0..LANES {
                e += (re[j] * re[j] + im[j] * im[j]) * (a[0][j] * a[0][j] + a[1][j] * a[1][j] + a[2][j] * a[2][j] + a[3][j] * a[3][j]);
            }
            if e < 1e-14 {
                self.damp[b] = 0.0;
                (re, im) = ([0.0; LANES], [0.0; LANES]);
            } else {
                alive = true;
            }
            self.re[k..k + LANES].copy_from_slice(&re);
            self.im[k..k + LANES].copy_from_slice(&im);
        }
        self.live = alive;
    }

    pub fn reset(&mut self) {
        self.re.fill(0.0);
        self.im.fill(0.0);
        self.live = false;
    }
}
