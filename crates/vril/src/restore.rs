//! VRIL Voice & Restoration Rack — dialogue repair, broadcast loudness and voice FX.
//!
//! Zero-dependency, pure-Rust tools for podcasters, journalists, filmmakers and
//! game designers. Everything here is an original implementation of published,
//! well-known techniques (no third-party code is vendored):
//!
//! * **Rumble HPF** and **De-Hum** (50/60 Hz + harmonics notch comb).
//! * **De-Click / De-Clip** — impulsive-event detection on the 2nd difference and
//!   flat-top run detection, repaired with cubic Hermite interpolation in a 64-sample
//!   look-ahead window (the approach popularised by Audacity's Repair / ClipFix).
//! * **Spectral Denoise** — 1024-pt STFT, minimum-statistics noise tracking or a
//!   learned noise print, decision-directed a-priori SNR (Ephraim–Malah) Wiener gain
//!   with a reduction floor and time/frequency smoothing against musical noise.
//! * **Plosive Tamer**, **De-Esser** (split-band, complementary subtraction, so the
//!   signal is bit-exact when idle), **Voice Rider** (VAD-gated slow leveler) and a
//!   **Clarity** dialogue EQ (de-box / presence / air).
//! * **Voice FX / Worldizer** — telephone, AM radio, walkie-talkie, megaphone,
//!   gramophone and through-the-wall voicings.
//! * **Loudness** — ITU-R BS.1770-4 / EBU R128 meter (momentary, short-term,
//!   gated integrated, LRA, 4x true-peak) and an auto-loudness normaliser with a
//!   look-ahead true-peak-safe ceiling limiter.
//!
//! The rack is split into a **pre** stage (repair & voice, runs before the main
//! VRIL chain) and a **post** stage (loudness normaliser + meter, runs last).

use crate::dsp::{db_to_lin, lin_to_db, Biquad, BiquadKind};
use core::f32::consts::PI;

// ---------------------------------------------------------------------------
// Parameter map (all values normalised 0..1, matching the WASM/UI contract)
// ---------------------------------------------------------------------------

pub const P_HPF_ON: usize = 0;
pub const P_HPF_FREQ: usize = 1;
pub const P_HUM_ON: usize = 2;
pub const P_HUM_FREQ: usize = 3;
pub const P_HUM_AMOUNT: usize = 4;
pub const P_CLICK_ON: usize = 5;
pub const P_CLICK_SENS: usize = 6;
pub const P_CLIP_ON: usize = 7;
pub const P_CLIP_THRESH: usize = 8;
pub const P_NR_ON: usize = 9;
pub const P_NR_AMOUNT: usize = 10;
pub const P_NR_SENS: usize = 11;
pub const P_PLOSIVE_ON: usize = 12;
pub const P_PLOSIVE_AMOUNT: usize = 13;
pub const P_DEESS_ON: usize = 14;
pub const P_DEESS_FREQ: usize = 15;
pub const P_DEESS_AMOUNT: usize = 16;
pub const P_RIDER_ON: usize = 17;
pub const P_RIDER_TARGET: usize = 18;
pub const P_RIDER_RANGE: usize = 19;
pub const P_CLARITY_ON: usize = 20;
pub const P_CLARITY_AMOUNT: usize = 21;
pub const P_VFX_MODE: usize = 22;
pub const P_VFX_MIX: usize = 23;
pub const P_LOUD_ON: usize = 24;
pub const P_LOUD_TARGET: usize = 25;
pub const P_LOUD_CEILING: usize = 26;
pub const NUM_PARAMS: usize = 27;

pub const CMD_LEARN_NOISE: u32 = 1;
pub const CMD_CLEAR_NOISE: u32 = 2;
pub const CMD_RESET_LOUDNESS: u32 = 3;

/// Number of log-spaced display bins for the noise-print / gain-mask visualiser.
pub const VIS_BINS: usize = 64;
/// Telemetry layout: 16 scalars + noise print + gain mask + input spectrum.
pub const TELEM_SCALARS: usize = 16;
pub const TELEM_LEN: usize = TELEM_SCALARS + VIS_BINS * 3;

pub const VFX_NAMES: &[&str] = &[
    "Off",
    "Telephone",
    "AM Radio",
    "Walkie-Talkie",
    "Megaphone",
    "Gramophone",
    "Through the Wall",
];

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn log_lerp(a: f32, b: f32, t: f32) -> f32 {
    a * (b / a).powf(t.clamp(0.0, 1.0))
}

#[inline]
fn coeff(time_s: f32, sr: f32) -> f32 {
    1.0 - (-1.0 / (time_s * sr).max(1.0)).exp()
}

// ---------------------------------------------------------------------------
// Minimal radix-2 complex FFT (in place)
// ---------------------------------------------------------------------------

struct Fft {
    n: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
    rev: Vec<usize>,
}

impl Fft {
    fn new(n: usize) -> Self {
        let bits = n.trailing_zeros();
        let rev = (0..n)
            .map(|i| i.reverse_bits() >> (usize::BITS - bits))
            .collect();
        let cos = (0..n / 2).map(|k| (2.0 * PI * k as f32 / n as f32).cos()).collect();
        let sin = (0..n / 2).map(|k| -(2.0 * PI * k as f32 / n as f32).sin()).collect();
        Self { n, cos, sin, rev }
    }

    /// Forward transform when `inverse == false`; unscaled inverse otherwise.
    fn run(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        let n = self.n;
        for i in 0..n {
            let j = self.rev[i];
            if j > i {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sgn = if inverse { -1.0 } else { 1.0 };
        let mut len = 2;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            let mut start = 0;
            while start < n {
                for k in 0..half {
                    let wr = self.cos[k * step];
                    let wi = self.sin[k * step] * sgn;
                    let a = start + k;
                    let b = a + half;
                    let tr = re[b] * wr - im[b] * wi;
                    let ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
                start += len;
            }
            len <<= 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Spectral denoiser (one channel)
// ---------------------------------------------------------------------------

const NR_N: usize = 1024;
const NR_HOP: usize = 256;
const NR_BINS: usize = NR_N / 2 + 1;

#[derive(Clone, Copy, PartialEq, Eq)]
enum NoiseMode {
    Adaptive,
    Learning,
    Learned,
}

struct SpectralDenoiser {
    win: Vec<f32>,
    in_fifo: Vec<f32>,
    out_acc: Vec<f32>,
    out_fifo: Vec<f32>,
    fifo_pos: usize,
    re: Vec<f32>,
    im: Vec<f32>,
    smooth_pow: Vec<f32>,
    noise: Vec<f32>,
    learn_acc: Vec<f32>,
    learn_frames: u32,
    prev_gain: Vec<f32>,
    prev_snr: Vec<f32>,
    gain_tmp: Vec<f32>,
    last_pow: Vec<f32>,
    frames: u64,
    reduction_db: f32,
}

impl SpectralDenoiser {
    fn new() -> Self {
        let win = (0..NR_N)
            .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / NR_N as f32).cos())
            .collect();
        Self {
            win,
            in_fifo: vec![0.0; NR_N],
            out_acc: vec![0.0; NR_N],
            out_fifo: vec![0.0; NR_HOP],
            fifo_pos: 0,
            re: vec![0.0; NR_N],
            im: vec![0.0; NR_N],
            smooth_pow: vec![0.0; NR_BINS],
            noise: vec![1e-9; NR_BINS],
            learn_acc: vec![0.0; NR_BINS],
            learn_frames: 0,
            prev_gain: vec![1.0; NR_BINS],
            prev_snr: vec![1.0; NR_BINS],
            gain_tmp: vec![1.0; NR_BINS],
            last_pow: vec![0.0; NR_BINS],
            frames: 0,
            reduction_db: 0.0,
        }
    }

    fn reset(&mut self) {
        self.in_fifo.fill(0.0);
        self.out_acc.fill(0.0);
        self.out_fifo.fill(0.0);
        self.fifo_pos = 0;
        self.prev_gain.fill(1.0);
        self.prev_snr.fill(1.0);
    }

    /// Process one sample; output is delayed by `NR_N` samples.
    #[inline]
    fn tick(&mut self, x: f32, fft: &Fft, cfg: &NrConfig, mode: &mut NoiseMode) -> f32 {
        let start = NR_N - NR_HOP;
        self.in_fifo[start + self.fifo_pos] = x;
        let y = self.out_fifo[self.fifo_pos];
        self.fifo_pos += 1;
        if self.fifo_pos == NR_HOP {
            self.fifo_pos = 0;
            self.process_frame(fft, cfg, mode);
            self.in_fifo.copy_within(NR_HOP.., 0);
        }
        y
    }

    fn process_frame(&mut self, fft: &Fft, cfg: &NrConfig, mode: &mut NoiseMode) {
        for i in 0..NR_N {
            self.re[i] = self.in_fifo[i] * self.win[i];
            self.im[i] = 0.0;
        }
        fft.run(&mut self.re, &mut self.im, false);
        self.frames += 1;

        // --- Noise estimation -------------------------------------------------
        let rise = cfg.rise_per_frame;
        for k in 0..NR_BINS {
            let p = self.re[k] * self.re[k] + self.im[k] * self.im[k];
            self.last_pow[k] = p;
            let sp = 0.7 * self.smooth_pow[k] + 0.3 * p;
            self.smooth_pow[k] = sp;
            match *mode {
                NoiseMode::Adaptive => {
                    // Continuous minimum tracking: fall instantly, rise slowly.
                    let n = self.noise[k];
                    self.noise[k] = if sp < n || self.frames < 8 { sp.max(1e-12) } else { n * rise };
                }
                NoiseMode::Learning => {
                    self.learn_acc[k] += p;
                }
                NoiseMode::Learned => {}
            }
        }
        if *mode == NoiseMode::Learning {
            self.learn_frames += 1;
            if self.learn_frames >= cfg.learn_frames {
                let inv = 1.0 / self.learn_frames as f32;
                for k in 0..NR_BINS {
                    self.noise[k] = (self.learn_acc[k] * inv).max(1e-12);
                }
                *mode = NoiseMode::Learned;
            }
        }

        // --- Gain computation (decision-directed Wiener) -----------------------
        let floor = cfg.floor;
        let bias = if *mode == NoiseMode::Learned { 1.0 } else { 1.6 };
        let over = cfg.over_sub * bias;
        for k in 0..NR_BINS {
            let nk = (self.noise[k] * over).max(1e-12);
            let post = self.last_pow[k] / nk;
            let prio = 0.96 * self.prev_gain[k] * self.prev_gain[k] * self.prev_snr[k]
                + 0.04 * (post - 1.0).max(0.0);
            let g = prio / (1.0 + prio);
            self.prev_snr[k] = post.min(1e4);
            self.gain_tmp[k] = g;
        }
        // Frequency smoothing (3-tap) against musical noise, then floor + release.
        for k in 0..NR_BINS {
            let a = self.gain_tmp[k.saturating_sub(1)];
            let b = self.gain_tmp[k];
            let c = self.gain_tmp[(k + 1).min(NR_BINS - 1)];
            let mut g = (0.25 * a + 0.5 * b + 0.25 * c).max(floor);
            let pg = self.prev_gain[k];
            if g < pg {
                g = pg + (g - pg) * cfg.attack;
            } else {
                g = pg + (g - pg) * cfg.release;
            }
            self.prev_gain[k] = g;
        }

        let (mut pin, mut pout) = (0.0f32, 0.0f32);
        for k in 0..NR_BINS {
            let g = self.prev_gain[k];
            pin += self.last_pow[k];
            pout += self.last_pow[k] * g * g;
            self.re[k] *= g;
            self.im[k] *= g;
            if k > 0 && k < NR_N / 2 {
                self.re[NR_N - k] = self.re[k];
                self.im[NR_N - k] = -self.im[k];
            }
        }
        if pin > 1e-6 {
            let red = 10.0 * (pout.max(1e-12) / pin).log10();
            self.reduction_db += (red - self.reduction_db) * 0.15;
        }
        fft.run(&mut self.re, &mut self.im, true);

        // Hann analysis + Hann synthesis at 75 % overlap sums to 1.5.
        let scale = 1.0 / (NR_N as f32 * 1.5);
        for i in 0..NR_N {
            self.out_acc[i] += self.re[i] * self.win[i] * scale;
        }
        self.out_fifo.copy_from_slice(&self.out_acc[..NR_HOP]);
        self.out_acc.copy_within(NR_HOP.., 0);
        let len = self.out_acc.len();
        self.out_acc[len - NR_HOP..].fill(0.0);
    }

    fn start_learning(&mut self) {
        self.learn_acc.fill(0.0);
        self.learn_frames = 0;
    }
}

struct NrConfig {
    floor: f32,
    over_sub: f32,
    rise_per_frame: f32,
    attack: f32,
    release: f32,
    learn_frames: u32,
}

// ---------------------------------------------------------------------------
// De-click / De-clip look-ahead repair (one channel)
// ---------------------------------------------------------------------------

const RP_LEN: usize = 256;
const RP_MASK: usize = RP_LEN - 1;
const RP_MAX_RUN: usize = 180;

struct Repairer {
    buf: [f32; RP_LEN],
    t: usize,
    run_start: Option<usize>,
    clean_after: usize,
    d2_env: f32,
    prev1: f32,
    prev2: f32,
    pub clicks: u32,
    pub clipped: u32,
    hang: usize,
}

impl Repairer {
    fn new() -> Self {
        Self {
            buf: [0.0; RP_LEN],
            t: 0,
            run_start: None,
            clean_after: 0,
            d2_env: 1e-4,
            prev1: 0.0,
            prev2: 0.0,
            clicks: 0,
            clipped: 0,
            hang: 0,
        }
    }

    fn reset(&mut self) {
        self.buf = [0.0; RP_LEN];
        self.run_start = None;
        self.clean_after = 0;
        self.hang = 0;
    }

    #[inline]
    fn at(&self, abs: usize) -> f32 {
        self.buf[abs & RP_MASK]
    }

    /// Cubic Hermite bridge across [a, b] (inclusive) using 2 good samples each side.
    fn bridge(&mut self, a: usize, b: usize) {
        if a < 2 {
            return;
        }
        let p0 = self.at(a - 1);
        let pm = self.at(a - 2);
        let p1 = self.at(b + 1);
        let pp = self.at(b + 2);
        let span = (b - a + 2) as f32;
        let m0 = (p0 - pm) * span;
        let m1 = (pp - p1) * span;
        for i in a..=b {
            let t = (i - a + 1) as f32 / span;
            let t2 = t * t;
            let t3 = t2 * t;
            let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
            let h10 = t3 - 2.0 * t2 + t;
            let h01 = -2.0 * t3 + 3.0 * t2;
            let h11 = t3 - t2;
            self.buf[i & RP_MASK] = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1;
        }
    }

    /// Process one sample with RP_LEN-sample latency.
    #[inline]
    fn tick(&mut self, x: f32, click_on: bool, click_k: f32, clip_on: bool, clip_lvl: f32) -> f32 {
        let t = self.t;
        let out = self.buf[t & RP_MASK]; // oldest sample (written RP_LEN ago)
        self.buf[t & RP_MASK] = x;

        // Detection
        let d2 = x - 2.0 * self.prev1 + self.prev2;
        let ad2 = d2.abs();
        let mut bad = false;
        let mut is_click = false;
        if click_on && ad2 > click_k * self.d2_env && ad2 > 2e-3 {
            bad = true;
            is_click = true;
        }
        if clip_on && x.abs() >= clip_lvl && self.prev1.abs() >= clip_lvl {
            bad = true;
        }
        // Envelope of |d2| excludes the detected events themselves.
        if !bad {
            self.d2_env += (ad2 - self.d2_env) * if ad2 > self.d2_env { 0.01 } else { 0.002 };
            self.d2_env = self.d2_env.max(1e-5);
        }
        self.prev2 = self.prev1;
        self.prev1 = x;

        if bad {
            // A click disturbs the 2nd difference for 2 samples on each side.
            let lead = if is_click { 2 } else { 1 };
            if self.run_start.is_none() {
                self.run_start = Some(t.saturating_sub(lead));
                if is_click {
                    self.clicks += 1;
                }
            }
            self.hang = if is_click { 2 } else { 0 };
            self.clean_after = 0;
            if is_click == false {
                self.clipped += 1;
            }
        } else if let Some(a) = self.run_start {
            if self.hang > 0 {
                self.hang -= 1;
            } else {
                self.clean_after += 1;
                if self.clean_after >= 2 {
                    // Run ended at t-2 (the two latest samples are good anchors).
                    let b = t - 2;
                    if b >= a && b - a < RP_MAX_RUN && t - a + 3 < RP_LEN {
                        self.bridge(a, b);
                    }
                    self.run_start = None;
                    self.clean_after = 0;
                }
            }
            if let Some(a2) = self.run_start {
                if t - a2 > RP_MAX_RUN + 4 {
                    self.run_start = None; // too long to repair: leave untouched
                }
            }
        }
        self.t = t.wrapping_add(1);
        out
    }
}

// ---------------------------------------------------------------------------
// BS.1770-4 / EBU R128 loudness meter
// ---------------------------------------------------------------------------

const HIST_MIN: f32 = -70.0;
const HIST_STEP: f32 = 0.1;
const HIST_BINS: usize = 800; // -70 .. +10 LUFS

struct KWeight {
    b: [f32; 3],
    a: [f32; 3],
    hb: [f32; 3],
    ha: [f32; 3],
    s1: [[f64; 2]; 2],
    s2: [[f64; 2]; 2],
}

impl KWeight {
    fn new(sr: f32) -> Self {
        let sr = sr as f64;
        // Shelving stage (libebur128 / BS.1770 derivation, valid for any sample rate)
        let f0 = 1681.974450955533;
        let g = 3.999843853973347;
        let q = 0.7071752369554196;
        let k = (core::f64::consts::PI * f0 / sr).tan();
        let vh = 10f64.powf(g / 20.0);
        let vb = vh.powf(0.4996667741545416);
        let a0 = 1.0 + k / q + k * k;
        let b = [
            ((vh + vb * k / q + k * k) / a0) as f32,
            (2.0 * (k * k - vh) / a0) as f32,
            ((vh - vb * k / q + k * k) / a0) as f32,
        ];
        let a = [1.0, (2.0 * (k * k - 1.0) / a0) as f32, ((1.0 - k / q + k * k) / a0) as f32];
        // RLB high-pass stage
        let f0 = 38.13547087602444;
        let q = 0.5003270373238773;
        let k = (core::f64::consts::PI * f0 / sr).tan();
        let d = 1.0 + k / q + k * k;
        let hb = [1.0, -2.0, 1.0];
        let ha = [1.0, (2.0 * (k * k - 1.0) / d) as f32, ((1.0 - k / q + k * k) / d) as f32];
        Self { b, a, hb, ha, s1: [[0.0; 2]; 2], s2: [[0.0; 2]; 2] }
    }

    #[inline]
    fn tick(&mut self, ch: usize, x: f32) -> f32 {
        let x = x as f64;
        let s = &mut self.s1[ch];
        let y = self.b[0] as f64 * x + s[0];
        s[0] = self.b[1] as f64 * x - self.a[1] as f64 * y + s[1];
        s[1] = self.b[2] as f64 * x - self.a[2] as f64 * y;
        let s = &mut self.s2[ch];
        let z = self.hb[0] as f64 * y + s[0];
        s[0] = self.hb[1] as f64 * y - self.ha[1] as f64 * z + s[1];
        s[1] = self.hb[2] as f64 * y - self.ha[2] as f64 * z;
        z as f32
    }
}

/// 4x polyphase true-peak estimator (BS.1770-4 Annex 2 style, 48-tap windowed sinc).
struct TruePeak {
    hist: [[f32; 12]; 2],
    pos: usize,
    taps: [[f32; 12]; 4],
}

impl TruePeak {
    fn new() -> Self {
        let mut taps = [[0.0f32; 12]; 4];
        for (ph, row) in taps.iter_mut().enumerate() {
            for (j, tap) in row.iter_mut().enumerate() {
                let n = (j * 4 + ph) as f32 - 23.5 + 0.5;
                let x = n / 4.0;
                let sinc = if x.abs() < 1e-6 { 1.0 } else { (PI * x).sin() / (PI * x) };
                let w = 0.5 - 0.5 * (2.0 * PI * (j * 4 + ph) as f32 / 47.0).cos();
                *tap = sinc * w;
            }
        }
        Self { hist: [[0.0; 12]; 2], pos: 0, taps }
    }

    #[inline]
    fn tick(&mut self, l: f32, r: f32) -> f32 {
        let p = self.pos;
        self.hist[0][p] = l;
        self.hist[1][p] = r;
        self.pos = (p + 1) % 12;
        let mut m = l.abs().max(r.abs());
        for ch in 0..2 {
            for ph in 0..4 {
                let mut acc = 0.0;
                for j in 0..12 {
                    let idx = (self.pos + 11 - j) % 12;
                    acc += self.hist[ch][idx] * self.taps[ph][j];
                }
                m = m.max(acc.abs());
            }
        }
        m
    }
}

struct LoudnessMeter {
    kw: KWeight,
    sub_len: usize,
    sub_pos: usize,
    sub_acc: f64,
    subs: [f64; 30],
    sub_count: usize,
    sub_idx: usize,
    hist_i: Vec<u32>,
    hist_s: Vec<u32>,
    pub momentary: f32,
    pub short_term: f32,
    pub integrated: f32,
    pub lra: f32,
    pub tp_hold: f32,
    pub tp_now: f32,
    tp: TruePeak,
}

impl LoudnessMeter {
    fn new(sr: f32) -> Self {
        Self {
            kw: KWeight::new(sr),
            sub_len: (sr * 0.1) as usize,
            sub_pos: 0,
            sub_acc: 0.0,
            subs: [0.0; 30],
            sub_count: 0,
            sub_idx: 0,
            hist_i: vec![0; HIST_BINS],
            hist_s: vec![0; HIST_BINS],
            momentary: -70.0,
            short_term: -70.0,
            integrated: -70.0,
            lra: 0.0,
            tp_hold: -70.0,
            tp_now: -70.0,
            tp: TruePeak::new(),
        }
    }

    fn reset(&mut self) {
        self.hist_i.fill(0);
        self.hist_s.fill(0);
        self.integrated = -70.0;
        self.lra = 0.0;
        self.tp_hold = -70.0;
    }

    #[inline]
    fn energy_to_lufs(e: f64) -> f32 {
        if e <= 1e-12 {
            -70.0
        } else {
            (-0.691 + 10.0 * e.log10()) as f32
        }
    }

    fn hist_bin(l: f32) -> Option<usize> {
        if l < HIST_MIN {
            return None;
        }
        Some((((l - HIST_MIN) / HIST_STEP) as usize).min(HIST_BINS - 1))
    }

    fn bin_lufs(i: usize) -> f32 {
        HIST_MIN + (i as f32 + 0.5) * HIST_STEP
    }

    fn lufs_to_energy(l: f32) -> f64 {
        10f64.powf((l as f64 + 0.691) / 10.0)
    }

    fn gated_mean(hist: &[u32], rel_db: f32) -> Option<f32> {
        let mut e = 0.0f64;
        let mut n = 0u64;
        for (i, &c) in hist.iter().enumerate() {
            if c > 0 {
                e += Self::lufs_to_energy(Self::bin_lufs(i)) * c as f64;
                n += c as u64;
            }
        }
        if n == 0 {
            return None;
        }
        let rel = Self::energy_to_lufs(e / n as f64) + rel_db;
        let mut e2 = 0.0f64;
        let mut n2 = 0u64;
        for (i, &c) in hist.iter().enumerate() {
            if c > 0 && Self::bin_lufs(i) >= rel {
                e2 += Self::lufs_to_energy(Self::bin_lufs(i)) * c as f64;
                n2 += c as u64;
            }
        }
        if n2 == 0 {
            None
        } else {
            Some(Self::energy_to_lufs(e2 / n2 as f64))
        }
    }

    fn compute_lra(&mut self) {
        let mut total = 0u64;
        let mut e = 0.0f64;
        for (i, &c) in self.hist_s.iter().enumerate() {
            e += Self::lufs_to_energy(Self::bin_lufs(i)) * c as f64;
            total += c as u64;
        }
        if total < 10 {
            self.lra = 0.0;
            return;
        }
        let rel = Self::energy_to_lufs(e / total as f64) - 20.0;
        let mut vals = 0u64;
        for (i, &c) in self.hist_s.iter().enumerate() {
            if Self::bin_lufs(i) >= rel {
                vals += c as u64;
            }
        }
        if vals < 2 {
            self.lra = 0.0;
            return;
        }
        let lo_t = (vals as f64 * 0.10) as u64;
        let hi_t = (vals as f64 * 0.95) as u64;
        let (mut acc, mut lo, mut hi) = (0u64, None, None);
        for (i, &c) in self.hist_s.iter().enumerate() {
            if Self::bin_lufs(i) < rel {
                continue;
            }
            acc += c as u64;
            if lo.is_none() && acc > lo_t {
                lo = Some(Self::bin_lufs(i));
            }
            if hi.is_none() && acc > hi_t {
                hi = Some(Self::bin_lufs(i));
            }
        }
        self.lra = match (lo, hi) {
            (Some(a), Some(b)) => (b - a).max(0.0),
            _ => 0.0,
        };
    }

    fn process(&mut self, l: &[f32], r: &[f32]) {
        for i in 0..l.len() {
            let tp = self.tp.tick(l[i], r[i]);
            let tp_db = lin_to_db(tp);
            self.tp_now = self.tp_now.max(tp_db);
            if tp_db > self.tp_hold {
                self.tp_hold = tp_db;
            }

            let a = self.kw.tick(0, l[i]) as f64;
            let b = self.kw.tick(1, r[i]) as f64;
            self.sub_acc += a * a + b * b;
            self.sub_pos += 1;
            if self.sub_pos >= self.sub_len {
                self.end_subblock();
            }
        }
    }

    fn end_subblock(&mut self) {
        let e = self.sub_acc / self.sub_len as f64;
        self.sub_acc = 0.0;
        self.sub_pos = 0;
        self.subs[self.sub_idx] = e;
        self.sub_idx = (self.sub_idx + 1) % 30;
        self.sub_count = (self.sub_count + 1).min(30);

        let mean_last = |n: usize, subs: &[f64; 30], idx: usize| -> f64 {
            let mut s = 0.0;
            for k in 1..=n {
                s += subs[(idx + 30 - k) % 30];
            }
            s / n as f64
        };
        if self.sub_count >= 4 {
            let m = Self::energy_to_lufs(mean_last(4, &self.subs, self.sub_idx));
            self.momentary = m;
            if m > -70.0 {
                if let Some(b) = Self::hist_bin(m) {
                    self.hist_i[b] += 1;
                }
            }
            self.integrated = Self::gated_mean(&self.hist_i, -10.0).unwrap_or(-70.0);
        } else {
            self.momentary = Self::energy_to_lufs(mean_last(self.sub_count.max(1), &self.subs, self.sub_idx));
        }
        if self.sub_count >= 30 {
            let s = Self::energy_to_lufs(mean_last(30, &self.subs, self.sub_idx));
            self.short_term = s;
            if s > -70.0 {
                if let Some(b) = Self::hist_bin(s) {
                    self.hist_s[b] += 1;
                }
            }
            if self.sub_idx % 10 == 0 {
                self.compute_lra();
            }
        } else {
            self.short_term = self.momentary;
        }
    }
}

// ---------------------------------------------------------------------------
// Look-ahead ceiling limiter (stereo-linked)
// ---------------------------------------------------------------------------

const LA_LEN: usize = 96; // 2 ms @ 48 kHz

struct LookaheadLimiter {
    tp: TruePeak,
    dl: [[f32; LA_LEN]; 2],
    pos: usize,
    gain: f32,
    target: f32,
    hold: usize,
    rel: f32,
    att: f32,
}

impl LookaheadLimiter {
    fn new(sr: f32) -> Self {
        Self {
            tp: TruePeak::new(),
            dl: [[0.0; LA_LEN]; 2],
            pos: 0,
            gain: 1.0,
            target: 1.0,
            hold: 0,
            rel: coeff(0.12, sr),
            att: 1.0 / (LA_LEN as f32 * 0.5),
        }
    }

    #[inline]
    fn tick(&mut self, l: f32, r: f32, ceiling: f32) -> (f32, f32) {
        // Detect on the 4x-interpolated signal so inter-sample peaks respect the ceiling too.
        let peak = self.tp.tick(l, r);
        let need = if peak > ceiling { ceiling / peak } else { 1.0 };
        if need < self.target {
            self.target = need;
            self.hold = LA_LEN;
        } else if self.hold > 0 {
            self.hold -= 1;
        } else {
            self.target += (1.0 - self.target) * self.rel;
        }
        // Linear-ish ramp towards target within the look-ahead window
        if self.target < self.gain {
            self.gain = (self.gain - self.att).max(self.target);
        } else {
            self.gain += (self.target - self.gain) * self.rel;
        }
        let p = self.pos;
        let ol = self.dl[0][p];
        let or = self.dl[1][p];
        self.dl[0][p] = l;
        self.dl[1][p] = r;
        self.pos = (p + 1) % LA_LEN;
        let g = self.gain;
        ((ol * g).clamp(-ceiling, ceiling), (or * g).clamp(-ceiling, ceiling))
    }
}

// ---------------------------------------------------------------------------
// The rack
// ---------------------------------------------------------------------------

pub struct VoiceRack {
    sr: f32,
    params: [f32; NUM_PARAMS],

    hpf: [[Biquad; 2]; 2],
    hum: [[Biquad; 8]; 2],
    hum_stages: usize,
    repair: [Repairer; 2],
    fft: Fft,
    nr: [SpectralDenoiser; 2],
    nr_mode: NoiseMode,
    nr_cfg: NrConfig,
    nr_was_on: bool,

    plo_lp: [Biquad; 2],
    plo_mid: [Biquad; 2],
    plo_env_lo: f32,
    plo_env_mid: f32,
    plo_gain: f32,

    ess_hp: [Biquad; 2],
    ess_env_hi: f32,
    ess_env_full: f32,
    ess_gain: f32,

    rider_env: f32,
    vad_env: f32,
    rider_floor: f32,
    rider_gain_db: f32,
    vad: f32,

    clarity: [[Biquad; 3]; 2],

    vfx: [[Biquad; 4]; 2],
    vfx_mode: usize,
    vfx_noise: u32,
    vfx_env: f32,

    loud_in: LoudnessMeter,
    meter: LoudnessMeter,
    loud_gain_db: f32,
    limiter: LookaheadLimiter,

    // visualisation
    pub telemetry: [f32; TELEM_LEN],
    nr_reduction_db: f32,
    ess_gr_db: f32,
    plo_gr_db: f32,
    vis_map: Vec<(usize, usize)>,
}

impl VoiceRack {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut r = Self {
            sr,
            params: Self::default_params(),
            hpf: [[Biquad::default(); 2]; 2],
            hum: [[Biquad::default(); 8]; 2],
            hum_stages: 0,
            repair: [Repairer::new(), Repairer::new()],
            fft: Fft::new(NR_N),
            nr: [SpectralDenoiser::new(), SpectralDenoiser::new()],
            nr_mode: NoiseMode::Adaptive,
            nr_cfg: NrConfig { floor: 0.1, over_sub: 1.0, rise_per_frame: 1.004, attack: 0.6, release: 0.25, learn_frames: 200 },
            nr_was_on: false,
            plo_lp: [Biquad::default(); 2],
            plo_mid: [Biquad::default(); 2],
            plo_env_lo: 0.0,
            plo_env_mid: 0.0,
            plo_gain: 1.0,
            ess_hp: [Biquad::default(); 2],
            ess_env_hi: 0.0,
            ess_env_full: 0.0,
            ess_gain: 1.0,
            rider_env: 0.0,
            vad_env: 0.0,
            rider_floor: 1e-4,
            rider_gain_db: 0.0,
            vad: 0.0,
            clarity: [[Biquad::default(); 3]; 2],
            vfx: [[Biquad::default(); 4]; 2],
            vfx_mode: 0,
            vfx_noise: 0x1234_5678,
            vfx_env: 0.0,
            loud_in: LoudnessMeter::new(sr),
            meter: LoudnessMeter::new(sr),
            loud_gain_db: 0.0,
            limiter: LookaheadLimiter::new(sr),
            telemetry: [0.0; TELEM_LEN],
            nr_reduction_db: 0.0,
            ess_gr_db: 0.0,
            plo_gr_db: 0.0,
            vis_map: Vec::new(),
        };
        r.build_vis_map();
        r.update_all();
        r
    }

    pub fn default_params() -> [f32; NUM_PARAMS] {
        let mut p = [0.0; NUM_PARAMS];
        p[P_HPF_FREQ] = 0.35; // ~80 Hz
        p[P_HUM_FREQ] = 0.0; // 50 Hz
        p[P_HUM_AMOUNT] = 0.5;
        p[P_CLICK_SENS] = 0.5;
        p[P_CLIP_THRESH] = 0.85;
        p[P_NR_AMOUNT] = 0.5;
        p[P_NR_SENS] = 0.5;
        p[P_PLOSIVE_AMOUNT] = 0.5;
        p[P_DEESS_FREQ] = 0.4;
        p[P_DEESS_AMOUNT] = 0.5;
        p[P_RIDER_TARGET] = 0.55;
        p[P_RIDER_RANGE] = 0.5;
        p[P_CLARITY_AMOUNT] = 0.5;
        p[P_VFX_MIX] = 1.0;
        p[P_LOUD_TARGET] = 0.5; // see loud_target_lufs
        p[P_LOUD_CEILING] = 0.833; // -1 dBTP
        p
    }

    pub fn params(&self) -> &[f32; NUM_PARAMS] {
        &self.params
    }

    fn build_vis_map(&mut self) {
        self.vis_map.clear();
        let bin_hz = self.sr / NR_N as f32;
        for i in 0..VIS_BINS {
            let f0 = log_lerp(30.0, 20000.0_f32.min(self.sr * 0.49), i as f32 / VIS_BINS as f32);
            let f1 = log_lerp(30.0, 20000.0_f32.min(self.sr * 0.49), (i + 1) as f32 / VIS_BINS as f32);
            let a = ((f0 / bin_hz) as usize).clamp(1, NR_BINS - 1);
            let b = ((f1 / bin_hz) as usize).clamp(a, NR_BINS - 1);
            self.vis_map.push((a, b));
        }
    }

    // ----- parameter helpers -------------------------------------------------
    fn on(&self, idx: usize) -> bool {
        self.params[idx] >= 0.5
    }

    pub fn loud_target_lufs(&self) -> f32 {
        // 0 -> -31, 1 -> -9 LUFS ; 0.5 -> -20 ... UI snaps to -14/-16/-19/-23/-24
        lerp(-31.0, -9.0, self.params[P_LOUD_TARGET])
    }

    fn loud_ceiling_db(&self) -> f32 {
        lerp(-6.0, 0.0, self.params[P_LOUD_CEILING])
    }

    pub fn set_param(&mut self, idx: usize, v: f32) -> bool {
        if idx >= NUM_PARAMS {
            return false;
        }
        self.params[idx] = v.clamp(0.0, 1.0);
        self.update_all();
        true
    }

    pub fn command(&mut self, cmd: u32) {
        match cmd {
            CMD_LEARN_NOISE => {
                self.nr_mode = NoiseMode::Learning;
                for d in self.nr.iter_mut() {
                    d.start_learning();
                }
            }
            CMD_CLEAR_NOISE => {
                self.nr_mode = NoiseMode::Adaptive;
            }
            CMD_RESET_LOUDNESS => {
                self.meter.reset();
                self.loud_in.reset();
            }
            _ => {}
        }
    }

    fn update_all(&mut self) {
        let sr = self.sr;
        let p = self.params;
        let hpf_hz = log_lerp(20.0, 300.0, p[P_HPF_FREQ]);
        for ch in 0..2 {
            self.hpf[ch][0].set_params(BiquadKind::HighPass, hpf_hz, 0.54, 0.0, sr);
            self.hpf[ch][1].set_params(BiquadKind::HighPass, hpf_hz, 1.31, 0.0, sr);
        }

        let base = if p[P_HUM_FREQ] >= 0.5 { 60.0 } else { 50.0 };
        let amt = p[P_HUM_AMOUNT];
        self.hum_stages = 2 + (amt * 6.0).round() as usize; // 2..8 harmonics
        let q = lerp(8.0, 30.0, amt);
        for ch in 0..2 {
            for h in 0..8 {
                let f = base * (h + 1) as f32;
                self.hum[ch][h].set_params(BiquadKind::Notch, f, q, 0.0, sr);
            }
        }

        // NR: amount -> 6..36 dB of reduction, sensitivity -> over-subtraction
        let red_db = lerp(6.0, 36.0, p[P_NR_AMOUNT]);
        self.nr_cfg.floor = db_to_lin(-red_db);
        self.nr_cfg.over_sub = lerp(0.6, 3.0, p[P_NR_SENS]);
        let frame_s = NR_HOP as f32 / sr;
        self.nr_cfg.rise_per_frame = db_to_lin(4.0 * frame_s * 2.0).powi(1); // ~4 dB/s power rise
        self.nr_cfg.learn_frames = ((1.5 / frame_s) as u32).max(20);
        self.nr_cfg.attack = 0.7;
        self.nr_cfg.release = 0.3;

        for ch in 0..2 {
            self.plo_lp[ch].set_params(BiquadKind::LowPass, 160.0, 0.707, 0.0, sr);
            self.plo_mid[ch].set_params(BiquadKind::BandPass, 1200.0, 0.5, 0.0, sr);
            let ess_hz = log_lerp(3000.0, 10000.0, p[P_DEESS_FREQ]);
            self.ess_hp[ch].set_params(BiquadKind::HighPass, ess_hz, 0.707, 0.0, sr);

            let c = p[P_CLARITY_AMOUNT];
            self.clarity[ch][0].set_params(BiquadKind::Peak, 380.0, 1.1, -5.0 * c, sr);
            self.clarity[ch][1].set_params(BiquadKind::Peak, 3200.0, 0.9, 4.5 * c, sr);
            self.clarity[ch][2].set_params(BiquadKind::HighShelf, 10000.0, 0.7, 3.5 * c, sr);
        }

        let n = VFX_NAMES.len();
        self.vfx_mode = ((p[P_VFX_MODE] * (n - 1) as f32).round() as usize).min(n - 1);
        let (hp, lp, pk_f, pk_g, pk_q) = match self.vfx_mode {
            1 => (300.0, 3400.0, 1800.0, 4.0, 1.2),   // telephone
            2 => (180.0, 4500.0, 2500.0, 3.0, 0.8),   // AM radio
            3 => (550.0, 2800.0, 1500.0, 6.0, 1.5),   // walkie-talkie
            4 => (420.0, 4200.0, 1600.0, 9.0, 2.2),   // megaphone
            5 => (320.0, 5200.0, 900.0, 5.0, 0.9),    // gramophone
            6 => (60.0, 420.0, 180.0, 4.0, 0.8),      // through the wall
            _ => (20.0, 20000.0, 1000.0, 0.0, 1.0),
        };
        for ch in 0..2 {
            self.vfx[ch][0].set_params(BiquadKind::HighPass, hp, 0.9, 0.0, sr);
            self.vfx[ch][1].set_params(BiquadKind::HighPass, hp, 0.6, 0.0, sr);
            self.vfx[ch][2].set_params(BiquadKind::LowPass, lp, 0.9, 0.0, sr);
            self.vfx[ch][3].set_params(BiquadKind::Peak, pk_f, pk_q, pk_g, sr);
        }
    }

    pub fn reset(&mut self) {
        for ch in 0..2 {
            for b in self.hpf[ch].iter_mut() {
                b.reset();
            }
            for b in self.hum[ch].iter_mut() {
                b.reset();
            }
            self.repair[ch].reset();
            self.nr[ch].reset();
        }
    }

    /// Total latency added by the rack (pre + post stages) in samples (for host delay compensation).
    pub fn latency_samples(&self) -> usize {
        let mut l = 0;
        if self.on(P_CLICK_ON) || self.on(P_CLIP_ON) {
            l += RP_LEN;
        }
        if self.on(P_NR_ON) {
            l += NR_N;
        }
        if self.on(P_LOUD_ON) {
            l += LA_LEN;
        }
        l
    }

    /// Restoration & voice stage — run *before* the main VRIL chain.
    pub fn process_pre(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        let sr = self.sr;
        let hpf_on = self.on(P_HPF_ON);
        let hum_on = self.on(P_HUM_ON);
        let click_on = self.on(P_CLICK_ON);
        let clip_on = self.on(P_CLIP_ON);
        let nr_on = self.on(P_NR_ON);
        let plo_on = self.on(P_PLOSIVE_ON);
        let ess_on = self.on(P_DEESS_ON);
        let rider_on = self.on(P_RIDER_ON);
        let clar_on = self.on(P_CLARITY_ON);
        let vfx_on = self.vfx_mode != 0;

        if nr_on && !self.nr_was_on {
            for d in self.nr.iter_mut() {
                d.reset();
            }
        }
        self.nr_was_on = nr_on;

        let click_k = lerp(28.0, 7.0, self.params[P_CLICK_SENS]);
        let clip_lvl = lerp(0.5, 0.999, self.params[P_CLIP_THRESH]);
        let plo_thr = lerp(6.0, 1.5, self.params[P_PLOSIVE_AMOUNT]);
        let ess_thr = lerp(0.6, 0.12, self.params[P_DEESS_AMOUNT]);
        let ess_max_gr = lerp(6.0, 18.0, self.params[P_DEESS_AMOUNT]);
        let rider_target = lerp(-36.0, -12.0, self.params[P_RIDER_TARGET]);
        let rider_range = lerp(3.0, 18.0, self.params[P_RIDER_RANGE]);
        let vfx_mix = self.params[P_VFX_MIX];

        let a_fast = coeff(0.0008, sr);
        let r_fast = coeff(0.060, sr);
        let r_ess = coeff(0.045, sr);
        let a_rms = coeff(0.300, sr);
        let g_smooth = coeff(0.450, sr);
        let floor_rise = coeff(12.0, sr);
        let floor_fall = coeff(0.08, sr);
        let a_vad = coeff(0.025, sr);
        let vad_k = coeff(0.04, sr);

        let mut ess_min = 1.0f32;
        let mut plo_min = 1.0f32;
        let mut in_pow = 0.0f32;
        let mut out_pow = 0.0f32;

        for i in 0..n {
            let mut s = [left[i], right[i]];

            for ch in 0..2 {
                let mut x = s[ch];
                if hpf_on {
                    let y = self.hpf[ch][0].tick(x);
                    x = self.hpf[ch][1].tick(y);
                }
                if hum_on {
                    for h in 0..self.hum_stages {
                        x = self.hum[ch][h].tick(x);
                    }
                }
                if click_on || clip_on {
                    x = self.repair[ch].tick(x, click_on, click_k, clip_on, clip_lvl);
                }
                s[ch] = x;
            }

            if nr_on {
                in_pow += s[0] * s[0] + s[1] * s[1];
                let mut mode = self.nr_mode;
                let a = self.nr[0].tick(s[0], &self.fft, &self.nr_cfg, &mut mode);
                let mut mode_r = self.nr_mode;
                let b = self.nr[1].tick(s[1], &self.fft, &self.nr_cfg, &mut mode_r);
                // Both channels share learn timing: adopt the left channel's state.
                if mode != self.nr_mode {
                    self.nr_mode = mode;
                }
                s = [a, b];
                out_pow += a * a + b * b;
            }

            if plo_on {
                let lo0 = self.plo_lp[0].tick(s[0]);
                let lo1 = self.plo_lp[1].tick(s[1]);
                let m0 = self.plo_mid[0].tick(s[0]);
                let m1 = self.plo_mid[1].tick(s[1]);
                let lo = lo0.abs().max(lo1.abs());
                let mid = m0.abs().max(m1.abs());
                self.plo_env_lo += (lo - self.plo_env_lo) * if lo > self.plo_env_lo { a_fast } else { r_fast };
                self.plo_env_mid += (mid - self.plo_env_mid) * if mid > self.plo_env_mid { a_fast } else { r_fast };
                let ratio = self.plo_env_lo / (self.plo_env_mid + 1e-4);
                let target = if ratio > plo_thr && self.plo_env_lo > 0.02 {
                    (plo_thr / ratio).max(0.08)
                } else {
                    1.0
                };
                self.plo_gain += (target - self.plo_gain) * if target < self.plo_gain { 0.2 } else { r_fast };
                let k = 1.0 - self.plo_gain;
                s[0] -= k * lo0;
                s[1] -= k * lo1;
                plo_min = plo_min.min(self.plo_gain);
            }

            if ess_on {
                let h0 = self.ess_hp[0].tick(s[0]);
                let h1 = self.ess_hp[1].tick(s[1]);
                let hi = h0.abs().max(h1.abs());
                let full = s[0].abs().max(s[1].abs());
                self.ess_env_hi += (hi - self.ess_env_hi) * if hi > self.ess_env_hi { a_fast } else { r_ess };
                self.ess_env_full += (full - self.ess_env_full) * if full > self.ess_env_full { a_fast } else { r_ess };
                let ratio = self.ess_env_hi / (self.ess_env_full + 1e-6);
                let mut target = 1.0;
                if ratio > ess_thr && self.ess_env_hi > 0.003 {
                    let over_db = lin_to_db(ratio / ess_thr);
                    target = db_to_lin(-(over_db * 3.0).min(ess_max_gr));
                }
                self.ess_gain += (target - self.ess_gain) * if target < self.ess_gain { 0.3 } else { r_ess };
                let k = 1.0 - self.ess_gain;
                s[0] -= k * h0;
                s[1] -= k * h1;
                ess_min = ess_min.min(self.ess_gain);
            }

            if rider_on {
                let p = 0.5 * (s[0] * s[0] + s[1] * s[1]);
                self.rider_env += (p - self.rider_env) * a_rms;
                self.vad_env += (p - self.vad_env) * a_vad;
                let fast = self.vad_env.max(1e-10);
                // Minimum-tracking noise floor: falls fast, rises very slowly.
                let fc = if fast > self.rider_floor { floor_rise } else { floor_fall };
                self.rider_floor += (fast - self.rider_floor) * fc;
                let env_db = 10.0 * self.rider_env.max(1e-10).log10();
                let fast_db = 10.0 * fast.log10();
                let floor_db = 10.0 * self.rider_floor.max(1e-10).log10();
                let voiced = fast_db > -60.0 && fast_db > floor_db + 9.0;
                self.vad += ((if voiced { 1.0 } else { 0.0 }) - self.vad) * vad_k;
                if self.vad > 0.5 {
                    let want = (rider_target - env_db).clamp(-rider_range, rider_range);
                    self.rider_gain_db += (want - self.rider_gain_db) * g_smooth;
                }
                let g = db_to_lin(self.rider_gain_db);
                s[0] *= g;
                s[1] *= g;
            }

            if clar_on {
                for ch in 0..2 {
                    let mut x = s[ch];
                    for b in self.clarity[ch].iter_mut() {
                        x = b.tick(x);
                    }
                    s[ch] = x;
                }
            }

            if vfx_on {
                let mono = 0.5 * (s[0] + s[1]);
                let mut x = mono;
                for b in self.vfx[0].iter_mut() {
                    x = b.tick(x);
                }
                // Mode-specific non-linearity & noise
                self.vfx_noise ^= self.vfx_noise << 13;
                self.vfx_noise ^= self.vfx_noise >> 17;
                self.vfx_noise ^= self.vfx_noise << 5;
                let nz = (self.vfx_noise as f32 / u32::MAX as f32) * 2.0 - 1.0;
                self.vfx_env += (x.abs() - self.vfx_env) * 0.002;
                x = match self.vfx_mode {
                    1 => (x * 2.5).tanh() * 0.55,
                    2 => (x * 2.0).tanh() * 0.6 + nz * 0.004,
                    3 => {
                        let squelch = if self.vfx_env > 0.01 { 1.0 } else { 0.0 };
                        (x * 6.0).clamp(-0.5, 0.5) + nz * 0.02 * squelch
                    }
                    4 => (x * 4.0).tanh() * 0.5,
                    5 => (x * 1.6).tanh() * 0.7 + nz * 0.006 * (1.0 + (nz * 40.0).sin()),
                    6 => x * 1.4,
                    _ => x,
                };
                s[0] = lerp(s[0], x, vfx_mix);
                s[1] = lerp(s[1], x, vfx_mix);
            }

            left[i] = s[0];
            right[i] = s[1];
        }

        // Smoothed display values
        let ess_db = lin_to_db(ess_min);
        self.ess_gr_db += (ess_db - self.ess_gr_db) * if ess_db < self.ess_gr_db { 0.6 } else { 0.08 };
        let plo_db = lin_to_db(plo_min);
        self.plo_gr_db += (plo_db - self.plo_gr_db) * if plo_db < self.plo_gr_db { 0.6 } else { 0.08 };
        let _ = (in_pow, out_pow);
        if nr_on {
            self.nr_reduction_db = 0.5 * (self.nr[0].reduction_db + self.nr[1].reduction_db);
        } else {
            self.nr_reduction_db *= 0.9;
        }
        if !rider_on {
            self.rider_gain_db *= 0.98;
            self.vad *= 0.95;
        }
    }

    /// Loudness normaliser + ceiling limiter + BS.1770 meter — run *after* the chain.
    pub fn process_post(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        if self.on(P_LOUD_ON) {
            self.loud_in.process(&left[..n], &right[..n]);
            let src = if self.loud_in.short_term > -60.0 { self.loud_in.short_term } else { -70.0 };
            let target = self.loud_target_lufs();
            if src > -60.0 && self.loud_in.momentary > src - 12.0 {
                let want = (target - src).clamp(-20.0, 24.0);
                let k = coeff(2.5, self.sr) * n as f32;
                self.loud_gain_db += (want - self.loud_gain_db) * k.min(1.0);
            }
            let ceiling = db_to_lin(self.loud_ceiling_db() - 0.1);
            for i in 0..n {
                let g = db_to_lin(self.loud_gain_db);
                let (l, r) = self.limiter.tick(left[i] * g, right[i] * g, ceiling);
                left[i] = l;
                right[i] = r;
            }
        } else {
            self.loud_gain_db *= 0.95;
        }
        self.meter.process(&left[..n], &right[..n]);
        self.pack_telemetry();
    }

    fn pack_telemetry(&mut self) {
        let lat = self.latency_samples() as f32;
        let t = &mut self.telemetry;
        t[0] = self.meter.momentary;
        t[1] = self.meter.short_term;
        t[2] = self.meter.integrated;
        t[3] = self.meter.lra;
        t[4] = self.meter.tp_hold;
        t[5] = self.meter.tp_now;
        t[6] = self.nr_reduction_db;
        t[7] = self.ess_gr_db;
        t[8] = self.plo_gr_db;
        t[9] = self.rider_gain_db;
        t[10] = self.vad;
        t[11] = (self.repair[0].clicks + self.repair[1].clicks) as f32;
        t[12] = (self.repair[0].clipped + self.repair[1].clipped) as f32;
        t[13] = self.loud_gain_db;
        t[14] = match self.nr_mode {
            NoiseMode::Adaptive => 0.0,
            NoiseMode::Learning => 1.0,
            NoiseMode::Learned => 2.0,
        };
        t[15] = lat;
        self.meter.tp_now = -70.0;

        let nr = &self.nr[0];
        let over = self.nr_cfg.over_sub;
        for (i, &(a, b)) in self.vis_map.iter().enumerate() {
            let mut nmax = 0.0f32;
            let mut g = 0.0f32;
            let mut p = 0.0f32;
            for k in a..=b {
                nmax = nmax.max(nr.noise[k] * over);
                g += nr.prev_gain[k];
                p = p.max(nr.last_pow[k]);
            }
            let cnt = (b - a + 1) as f32;
            let norm = (NR_N as f32 * 0.25).powi(2); // Hann coherent gain -> dBFS-ish
            t[TELEM_SCALARS + i] = 10.0 * (nmax / norm).max(1e-12).log10();
            t[TELEM_SCALARS + VIS_BINS + i] = lin_to_db(g / cnt);
            t[TELEM_SCALARS + 2 * VIS_BINS + i] = 10.0 * (p / norm).max(1e-12).log10();
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(sr: f32, hz: f32, amp: f32, n: usize) -> Vec<f32> {
        (0..n).map(|i| (2.0 * PI * hz * i as f32 / sr).sin() * amp).collect()
    }

    fn run(rack: &mut VoiceRack, l: &mut [f32], r: &mut [f32]) {
        for (cl, cr) in l.chunks_mut(128).zip(r.chunks_mut(128)) {
            rack.process_pre(cl, cr);
            rack.process_post(cl, cr);
        }
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
    }

    #[test]
    fn idle_rack_is_transparent() {
        let sr = 48000.0;
        let mut rack = VoiceRack::new(sr);
        let src = sine(sr, 440.0, 0.3, 4800);
        let mut l = src.clone();
        let mut r = src.clone();
        run(&mut rack, &mut l, &mut r);
        for i in 0..l.len() {
            assert!((l[i] - src[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn loudness_meter_reads_1khz_reference() {
        // EBU Tech 3341: 1 kHz sine at -20 dBFS per channel (stereo) reads -20 LUFS (±0.1) …
        // with both channels equal the BS.1770 sum gives -23.0 + 3.01 ≈ -20.0 for -23 dBFS RMS? We
        // check the canonical case: amplitude 0.1 (−20 dBFS peak) stereo → −23.0 LUFS +3.0 = −20.0.
        let sr = 48000.0;
        let mut m = LoudnessMeter::new(sr);
        let s = sine(sr, 1000.0, 0.1, 48000 * 5);
        m.process(&s, &s);
        // RMS of 0.1 sine = -23.01 dBFS; K-weight ≈ +0.0 dB at 1k (≈ -0.69 compensated); two channels +3.01
        assert!((m.integrated - (-20.0)).abs() < 0.3, "integrated {}", m.integrated);
        assert!((m.momentary - (-20.0)).abs() < 0.3, "momentary {}", m.momentary);
        assert!(m.tp_hold < -19.5 && m.tp_hold > -20.6, "tp {}", m.tp_hold);
    }

    #[test]
    fn denoiser_reduces_stationary_noise_but_keeps_tone() {
        let sr = 48000.0;
        let mut rack = VoiceRack::new(sr);
        rack.set_param(P_NR_ON, 1.0);
        rack.set_param(P_NR_AMOUNT, 0.8);
        let n = 48000 * 3;
        let mut seed = 1u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as f32 / u32::MAX as f32 - 0.5) * 0.02
        };
        // Noise only for 3 s -> measure reduction in the last second
        let mut l: Vec<f32> = (0..n).map(|_| noise()).collect();
        let mut r = l.clone();
        let before = rms(&l[n - 48000..]);
        run(&mut rack, &mut l, &mut r);
        let after = rms(&l[n - 48000..]);
        assert!(lin_to_db(after / before) < -10.0, "noise reduced only {} dB", lin_to_db(after / before));

        // A loud tone over the same noise should survive (within 2 dB)
        let tone = sine(sr, 700.0, 0.3, n);
        let mut l: Vec<f32> = tone.iter().map(|t| t + noise()).collect();
        let mut r = l.clone();
        run(&mut rack, &mut l, &mut r);
        let lat = NR_N;
        let out = rms(&l[n - 48000..]);
        let ref_ = rms(&tone[n - 48000 - lat..n - lat]);
        assert!(lin_to_db(out / ref_).abs() < 2.0, "tone level changed {} dB", lin_to_db(out / ref_));
    }

    #[test]
    fn declicker_removes_impulses() {
        let sr = 48000.0;
        let mut rack = VoiceRack::new(sr);
        rack.set_param(P_CLICK_ON, 1.0);
        let n = 48000;
        let clean = sine(sr, 300.0, 0.2, n);
        let mut l = clean.clone();
        for k in (2000..n - 2000).step_by(4000) {
            l[k] += 0.6;
            l[k + 1] -= 0.4;
        }
        let mut r = l.clone();
        run(&mut rack, &mut l, &mut r);
        // compare against delayed clean reference
        let mut max_err = 0.0f32;
        for i in RP_LEN + 100..n {
            max_err = max_err.max((l[i] - clean[i - RP_LEN]).abs());
        }
        assert!(max_err < 0.08, "residual click error {max_err}");
        assert!(rack.telemetry[11] >= 10.0, "clicks counted {}", rack.telemetry[11]);
    }

    #[test]
    fn declipper_restores_overshoot() {
        let sr = 48000.0;
        let mut rack = VoiceRack::new(sr);
        rack.set_param(P_CLIP_ON, 1.0);
        rack.set_param(P_CLIP_THRESH, 0.98); // ~0.99
        let n = 9600;
        let clean = sine(sr, 200.0, 1.15, n);
        let mut l: Vec<f32> = clean.iter().map(|v| v.clamp(-0.995, 0.995)).collect();
        let mut r = l.clone();
        run(&mut rack, &mut l, &mut r);
        let peak = l.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(peak > 1.05, "de-clip should reconstruct peaks above the clip level, got {peak}");
    }

    #[test]
    fn loudness_normaliser_hits_target() {
        let sr = 48000.0;
        let mut rack = VoiceRack::new(sr);
        rack.set_param(P_LOUD_ON, 1.0);
        rack.set_param(P_LOUD_TARGET, (-23.0 + 31.0) / 22.0);
        let n = 48000 * 20;
        let mut l = sine(sr, 1000.0, 0.02, n);
        let mut r = l.clone();
        run(&mut rack, &mut l, &mut r);
        let st = rack.telemetry[1];
        assert!((st - (-23.0)).abs() < 1.0, "short-term {st}");

        // Hot square-ish material must respect a -1 dBTP ceiling (true peak, not sample peak)
        let mut rack = VoiceRack::new(sr);
        rack.set_param(P_LOUD_ON, 1.0);
        rack.set_param(P_LOUD_TARGET, (-9.0 + 31.0) / 22.0);
        rack.set_param(P_LOUD_CEILING, 5.0 / 6.0);
        let mut l: Vec<f32> = (0..48000 * 6).map(|i| ((i as f32 * 0.0731).sin() * 3.0).tanh() * 0.9).collect();
        let mut r = l.clone();
        run(&mut rack, &mut l, &mut r);
        let mut m = LoudnessMeter::new(sr);
        m.process(&l[48000 * 4..], &r[48000 * 4..]);
        assert!(m.tp_hold <= -0.9, "true peak {} exceeds ceiling", m.tp_hold);
    }

    #[test]
    fn rider_levels_speech_like_bursts_and_detects_voice() {
        let sr = 48000.0;
        let mut rack = VoiceRack::new(sr);
        rack.set_param(P_RIDER_ON, 1.0);
        rack.set_param(P_RIDER_TARGET, 0.5); // -24 dBFS
        rack.set_param(P_RIDER_RANGE, 1.0);
        let n = 48000 * 8;
        // quiet "syllables" at ~-40 dBFS RMS with pauses
        let mut l: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / sr;
                let syl = (2.0 * PI * 2.0 * t).sin().max(0.0);
                syl * 0.014 * (2.0 * PI * 180.0 * t).sin()
            })
            .collect();
        let mut r = l.clone();
        let mut vad_seen = 0.0f32;
        for (cl, cr) in l.chunks_mut(128).zip(r.chunks_mut(128)) {
            rack.process_pre(cl, cr);
            rack.process_post(cl, cr);
            vad_seen = vad_seen.max(rack.telemetry[10]);
        }
        assert!(vad_seen > 0.5, "VAD never triggered ({vad_seen})");
        assert!(rack.telemetry[9] > 6.0, "rider should boost quiet speech, gain {}", rack.telemetry[9]);
    }

    #[test]
    fn all_modes_are_finite() {
        let sr = 44100.0;
        let mut rack = VoiceRack::new(sr);
        for p in 0..NUM_PARAMS {
            rack.set_param(p, 1.0);
        }
        for m in 0..VFX_NAMES.len() {
            rack.set_param(P_VFX_MODE, m as f32 / (VFX_NAMES.len() - 1) as f32);
            let mut l = sine(sr, 220.0, 0.8, 8192);
            let mut r = sine(sr, 330.0, 0.8, 8192);
            run(&mut rack, &mut l, &mut r);
            assert!(l.iter().chain(r.iter()).all(|v| v.is_finite()));
            assert!(rack.telemetry.iter().all(|v| v.is_finite()));
        }
    }
}
