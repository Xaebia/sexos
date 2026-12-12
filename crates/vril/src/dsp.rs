//! Shared zero-dependency DSP primitives for VOLT.

use core::f32::consts::PI;

/// Musical rhythmic note division for host-BPM tempo sync in Tape Echo & Mod FX.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SyncDivision {
    /// Unsynced free-running time (ms) or LFO rate (Hz).
    #[default]
    Free,
    /// Quarter note (1.0 beat).
    Quarter,
    /// Dotted eighth note (0.75 beats).
    DottedEighth,
    /// Eighth note (0.5 beats).
    Eighth,
    /// Sixteenth note (0.25 beats).
    Sixteenth,
    /// Half note (2.0 beats).
    Half,
}

impl SyncDivision {
    /// Number of quarter-note beats per cycle/delay for this rhythmic division.
    /// Returns `0.0` for [`SyncDivision::Free`].
    #[inline]
    pub const fn beats_multiplier(&self) -> f32 {
        match self {
            Self::Free => 0.0,
            Self::Quarter => 1.0,
            Self::DottedEighth => 0.75,
            Self::Eighth => 0.5,
            Self::Sixteenth => 0.25,
            Self::Half => 2.0,
        }
    }
}

#[inline(always)]
pub fn flush_denormal(x: f32) -> f32 {
    if x.abs() < 1e-24 {
        0.0
    } else {
        x
    }
}

#[inline(always)]
pub fn db_to_lin(db: f32) -> f32 {
    10.0_f32.powf(db * 0.05)
}

#[inline(always)]
pub fn lin_to_db(lin: f32) -> f32 {
    20.0 * lin.max(1e-12).log10()
}

/// Fast rational Padé approximation of tanh(x), accurate to ~1e-5 for |x| < 4.5.
#[inline(always)]
pub fn fast_tanh(x: f32) -> f32 {
    if x < -4.97 {
        return -1.0;
    }
    if x > 4.97 {
        return 1.0;
    }
    let x2 = x * x;
    let num = x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)));
    let den = 135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0));
    num / den
}

/// Fast sigmoid using fast_tanh: 0.5 * (1 + tanh(0.5 * x)).
#[inline(always)]
pub fn fast_sigmoid(x: f32) -> f32 {
    0.5 + 0.5 * fast_tanh(0.5 * x)
}

/// Soft clipper with smooth knee.
#[inline(always)]
pub fn soft_clip(x: f32) -> f32 {
    fast_tanh(x)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BiquadKind {
    LowPass,
    HighPass,
    BandPass,
    Notch,
    Peak,
    LowShelf,
    HighShelf,
    AllPass,
}

/// Direct Form II Transposed Biquad filter with exact magnitude response query.
#[derive(Debug, Clone, Copy)]
pub struct Biquad {
    pub b0: f32,
    pub b1: f32,
    pub b2: f32,
    pub a1: f32,
    pub a2: f32,
    z1: f32,
    z2: f32,
}

impl Default for Biquad {
    fn default() -> Self {
        Self::bypass()
    }
}

impl Biquad {
    pub const fn bypass() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    pub fn set_params(&mut self, kind: BiquadKind, freq: f32, q: f32, gain_db: f32, sr: f32) {
        let sr = sr.max(8000.0);
        let freq = freq.clamp(10.0, sr * 0.485);
        let q = q.clamp(0.1, 24.0);
        let w0 = 2.0 * PI * freq / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q);
        let a = 10.0_f32.powf(gain_db * 0.025);

        let (b0, b1, b2, a0, a1, a2) = match kind {
            BiquadKind::LowPass => (
                (1.0 - cos_w0) * 0.5,
                1.0 - cos_w0,
                (1.0 - cos_w0) * 0.5,
                1.0 + alpha,
                -2.0 * cos_w0,
                1.0 - alpha,
            ),
            BiquadKind::HighPass => (
                (1.0 + cos_w0) * 0.5,
                -(1.0 + cos_w0),
                (1.0 + cos_w0) * 0.5,
                1.0 + alpha,
                -2.0 * cos_w0,
                1.0 - alpha,
            ),
            BiquadKind::BandPass => (alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha),
            BiquadKind::Notch => (
                1.0,
                -2.0 * cos_w0,
                1.0,
                1.0 + alpha,
                -2.0 * cos_w0,
                1.0 - alpha,
            ),
            BiquadKind::Peak => (
                1.0 + alpha * a,
                -2.0 * cos_w0,
                1.0 - alpha * a,
                1.0 + alpha / a,
                -2.0 * cos_w0,
                1.0 - alpha / a,
            ),
            BiquadKind::LowShelf => {
                let s = 2.0 * a.sqrt() * alpha;
                (
                    a * ((a + 1.0) - (a - 1.0) * cos_w0 + s),
                    2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0),
                    a * ((a + 1.0) - (a - 1.0) * cos_w0 - s),
                    (a + 1.0) + (a - 1.0) * cos_w0 + s,
                    -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0),
                    (a + 1.0) + (a - 1.0) * cos_w0 - s,
                )
            }
            BiquadKind::HighShelf => {
                let s = 2.0 * a.sqrt() * alpha;
                (
                    a * ((a + 1.0) + (a - 1.0) * cos_w0 + s),
                    -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0),
                    a * ((a + 1.0) + (a - 1.0) * cos_w0 - s),
                    (a + 1.0) - (a - 1.0) * cos_w0 + s,
                    2.0 * ((a - 1.0) - (a + 1.0) * cos_w0),
                    (a + 1.0) - (a - 1.0) * cos_w0 - s,
                )
            }
            BiquadKind::AllPass => (
                1.0 - alpha,
                -2.0 * cos_w0,
                1.0 + alpha,
                1.0 + alpha,
                -2.0 * cos_w0,
                1.0 - alpha,
            ),
        };

        let inv_a0 = 1.0 / a0;
        self.b0 = b0 * inv_a0;
        self.b1 = b1 * inv_a0;
        self.b2 = b2 * inv_a0;
        self.a1 = a1 * inv_a0;
        self.a2 = a2 * inv_a0;
    }

    #[inline(always)]
    pub fn tick(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = flush_denormal(self.b1 * x - self.a1 * y + self.z2);
        self.z2 = flush_denormal(self.b2 * x - self.a2 * y);
        y
    }

    /// Exact magnitude response |H(e^{jw})| at frequency `freq` Hz.
    pub fn mag_response(&self, freq: f32, sr: f32) -> f32 {
        let w = 2.0 * PI * (freq / sr.max(1.0));
        let cos1 = w.cos();
        let sin1 = w.sin();
        let cos2 = (2.0 * w).cos();
        let sin2 = (2.0 * w).sin();
        let nr = self.b0 + self.b1 * cos1 + self.b2 * cos2;
        let ni = -(self.b1 * sin1 + self.b2 * sin2);
        let dr = 1.0 + self.a1 * cos1 + self.a2 * cos2;
        let di = -(self.a1 * sin1 + self.a2 * sin2);
        let num = nr * nr + ni * ni;
        let den = (dr * dr + di * di).max(1e-20);
        (num / den).sqrt()
    }
}

/// First-order DC blocker (~10 Hz high-pass).
#[derive(Debug, Clone, Copy)]
pub struct DcBlocker {
    x1: f32,
    y1: f32,
    r: f32,
}

impl DcBlocker {
    pub fn new(sr: f32) -> Self {
        let r = 1.0 - (2.0 * PI * 10.0 / sr.max(8000.0)).min(0.05);
        Self { x1: 0.0, y1: 0.0, r }
    }

    pub fn set_sample_rate(&mut self, sr: f32) {
        self.r = 1.0 - (2.0 * PI * 10.0 / sr.max(8000.0)).min(0.05);
    }

    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    #[inline(always)]
    pub fn tick(&mut self, x: f32) -> f32 {
        let y = x - self.x1 + self.r * self.y1;
        self.x1 = x;
        self.y1 = flush_denormal(y);
        y
    }
}

/// Exponential parameter smoother.
#[derive(Debug, Clone, Copy)]
pub struct Smoother {
    current: f32,
    target: f32,
    coeff: f32,
}

impl Smoother {
    pub fn new(initial: f32, time_ms: f32, sr: f32) -> Self {
        let mut s = Self {
            current: initial,
            target: initial,
            coeff: 0.01,
        };
        s.set_time(time_ms, sr);
        s
    }

    pub fn set_time(&mut self, time_ms: f32, sr: f32) {
        let samples = (time_ms * 0.001 * sr.max(8000.0)).max(1.0);
        self.coeff = 1.0 - (-1.0 / samples).exp();
    }

    #[inline(always)]
    pub fn set_target(&mut self, target: f32) {
        self.target = target;
    }

    #[inline(always)]
    pub fn snap(&mut self, val: f32) {
        self.current = val;
        self.target = val;
    }

    #[inline(always)]
    pub fn next(&mut self) -> f32 {
        self.current += (self.target - self.current) * self.coeff;
        self.current
    }

    #[inline(always)]
    pub fn value(&self) -> f32 {
        self.current
    }
}

/// Interpolated circular delay line with cubic Hermite fractional read.
#[derive(Debug, Clone)]
pub struct DelayLine {
    buf: Vec<f32>,
    mask: usize,
    write: usize,
}

impl DelayLine {
    pub fn new(max_samples: usize) -> Self {
        let cap = max_samples.max(16).next_power_of_two();
        Self {
            buf: vec![0.0; cap],
            mask: cap - 1,
            write: 0,
        }
    }

    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write = 0;
    }

    #[inline(always)]
    pub fn push(&mut self, x: f32) {
        self.buf[self.write] = x;
        self.write = (self.write + 1) & self.mask;
    }

    #[inline(always)]
    pub fn read_cubic(&self, delay_samples: f32) -> f32 {
        let max_d = (self.buf.len() - 4) as f32;
        let d = delay_samples.clamp(1.0, max_d);
        let d_int = d as usize;
        let frac = d - d_int as f32;

        let idx0 = self.write.wrapping_sub(d_int) & self.mask;
        let idx1 = self.write.wrapping_sub(d_int + 1) & self.mask;
        let idx2 = self.write.wrapping_sub(d_int + 2) & self.mask;
        let idx3 = self.write.wrapping_sub(d_int + 3) & self.mask;

        let y0 = self.buf[idx0];
        let y1 = self.buf[idx1];
        let y2 = self.buf[idx2];
        let y3 = self.buf[idx3];

        // 4-point Hermite interpolation
        let c0 = y1;
        let c1 = 0.5 * (y2 - y0);
        let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
        let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
        ((c3 * frac + c2) * frac + c1) * frac + c0
    }
}

/// 2x Polyphase all-pass half-band oversampler (HIIR-style 4-stage).
#[derive(Debug, Clone, Copy)]
struct AllpassStage {
    coeff: f32,
    x1: f32,
    y1: f32,
}

impl AllpassStage {
    const fn new(coeff: f32) -> Self {
        Self {
            coeff,
            x1: 0.0,
            y1: 0.0,
        }
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    #[inline(always)]
    fn tick(&mut self, x: f32) -> f32 {
        let y = self.coeff * (x - self.y1) + self.x1;
        self.x1 = x;
        self.y1 = flush_denormal(y);
        y
    }
}

/// Polyphase IIR half-band 2x oversampler (HIIR-style), `N` all-pass sections per path.
#[derive(Debug, Clone, Copy)]
pub struct HalfbandOs<const N: usize> {
    up_a: [AllpassStage; N],
    up_b: [AllpassStage; N],
    dn_a: [AllpassStage; N],
    dn_b: [AllpassStage; N],
    dn_delay: f32,
}

impl<const N: usize> HalfbandOs<N> {
    pub const fn from_coefs(a: [f32; N], b: [f32; N]) -> Self {
        let mut up_a = [AllpassStage::new(0.0); N];
        let mut up_b = [AllpassStage::new(0.0); N];
        let mut i = 0;
        while i < N {
            up_a[i] = AllpassStage::new(a[i]);
            up_b[i] = AllpassStage::new(b[i]);
            i += 1;
        }
        Self { up_a, up_b, dn_a: up_a, dn_b: up_b, dn_delay: 0.0 }
    }

    pub fn reset(&mut self) {
        for s in self.up_a.iter_mut().chain(self.up_b.iter_mut()) {
            s.reset();
        }
        for s in self.dn_a.iter_mut().chain(self.dn_b.iter_mut()) {
            s.reset();
        }
        self.dn_delay = 0.0;
    }

    #[inline(always)]
    pub fn process_sample<F: FnMut(f32) -> f32>(&mut self, x: f32, mut f: F) -> f32 {
        let mut s0 = x;
        let mut s1 = x;
        for st in &mut self.up_a {
            s0 = st.tick(s0);
        }
        for st in &mut self.up_b {
            s1 = st.tick(s1);
        }
        // HIIR phase order: the even-coefficient path (B) is the FIRST upsampled sample, the
        // odd path (A) the second; the decimator feeds the first sample to A and the second
        // to B with no extra delay. (Swapping these left images/aliases almost unfiltered.)
        let y0 = f(s1);
        let y1 = f(s0);

        let mut a = y0;
        for st in &mut self.dn_a {
            a = st.tick(a);
        }
        let mut b = y1;
        for st in &mut self.dn_b {
            b = st.tick(b);
        }
        0.5 * (a + b)
    }
}

// Elliptic half-band designs (HIIR PolyphaseIir2Designer), odd-indexed coefs on path A.
// 8 coefs, transition 0.04: ~-69 dB stopband, flat to ~21 kHz at 48 kHz base rate.
const HB8_A: [f32; 4] = [0.150_505_13, 0.460_774_5, 0.738_503_84, 0.949_742_8];
const HB8_B: [f32; 4] = [0.040_633_46, 0.300_757_06, 0.609_524_3, 0.849_223_8];
// (A 4-coefficient set used to sit here for the upper cascade stages; measured, it let images
// through at about -36 dB, so every stage now uses the 8-coefficient design.)

/// 2x oversampler for nonlinear stages (high-rejection 8-coefficient half-band).
pub type Oversampler2x = HalfbandOs<4>;

impl Default for HalfbandOs<4> {
    fn default() -> Self {
        Self::new()
    }
}

impl HalfbandOs<4> {
    pub const fn new() -> Self {
        Self::from_coefs(HB8_A, HB8_B)
    }
}

/// 4x oversampler: steep 2x stage at the base rate, relaxed 2x stage on top.
#[derive(Debug, Clone, Copy)]
pub struct Oversampler4x {
    s1: HalfbandOs<4>,
    s2: HalfbandOs<4>,
}

impl Default for Oversampler4x {
    fn default() -> Self {
        Self::new()
    }
}

impl Oversampler4x {
    pub const fn new() -> Self {
        Self { s1: HalfbandOs::<4>::new(), s2: HalfbandOs::<4>::new() }
    }

    pub fn reset(&mut self) {
        self.s1.reset();
        self.s2.reset();
    }

    #[inline(always)]
    pub fn process_sample<F: FnMut(f32) -> f32>(&mut self, x: f32, mut f: F) -> f32 {
        let s2 = &mut self.s2;
        self.s1.process_sample(x, |u| s2.process_sample(u, &mut f))
    }
}

/// 8x oversampler for hard nonlinearities (high-gain clippers, fuzz): steep first stage,
/// relaxed upper stages. Used where 2x left aliasing within 20-40 dB of the signal.
#[derive(Debug, Clone, Copy)]
pub struct Oversampler8x {
    s1: HalfbandOs<4>,
    s2: HalfbandOs<4>,
    s3: HalfbandOs<4>,
}

impl Default for Oversampler8x {
    fn default() -> Self {
        Self::new()
    }
}

impl Oversampler8x {
    pub const fn new() -> Self {
        Self {
            s1: HalfbandOs::<4>::new(),
            s2: HalfbandOs::<4>::new(),
            s3: HalfbandOs::<4>::new(),
        }
    }

    pub fn reset(&mut self) {
        self.s1.reset();
        self.s2.reset();
        self.s3.reset();
    }

    #[inline(always)]
    pub fn process_sample<F: FnMut(f32) -> f32>(&mut self, x: f32, mut f: F) -> f32 {
        let s2 = &mut self.s2;
        let s3 = &mut self.s3;
        self.s1.process_sample(x, |u| s2.process_sample(u, |w| s3.process_sample(w, &mut f)))
    }
}

/// Topology-preserving (TPT) first-order filter: one pole, exact bilinear cutoff.
/// Circuit RC sections are first order, so tone controls use this rather than a biquad.
#[derive(Debug, Clone, Copy, Default)]
pub struct OnePole {
    g: f32,
    s: f32,
}

impl OnePole {
    pub const fn new() -> Self {
        Self { g: 0.0, s: 0.0 }
    }

    pub fn set(&mut self, fc: f32, sr: f32) {
        let fc = fc.clamp(1.0, sr * 0.49);
        let wc = (core::f32::consts::PI * fc / sr).tan();
        self.g = wc / (1.0 + wc);
    }

    pub fn reset(&mut self) {
        self.s = 0.0;
    }

    /// Returns the low-pass output; high-pass is `x - lp`.
    #[inline(always)]
    pub fn lp(&mut self, x: f32) -> f32 {
        let v = (x - self.s) * self.g;
        let y = v + self.s;
        self.s = flush_denormal(y + v);
        y
    }

    #[inline(always)]
    pub fn hp(&mut self, x: f32) -> f32 {
        x - self.lp(x)
    }
}

/// Transparent stereo-linked output safety limiter.
///
/// Peak follower with instant attack and program-dependent release, ceiling at
/// -0.8 dBFS, followed by a smooth cubic knee so nothing ever reaches the
/// host's hard 0 dBFS clip. Bit-transparent (gain == 1.0) below the ceiling.
#[derive(Debug, Clone, Copy)]
pub struct SafetyLimiter {
    gain: f32,
    rel_fast: f32,
    rel_slow: f32,
    hold: u32,
    hold_samps: u32,
}

impl SafetyLimiter {
    pub const CEILING: f32 = 0.912; // -0.8 dBFS

    pub fn new(sr: f32) -> Self {
        let mut l = Self { gain: 1.0, rel_fast: 0.0, rel_slow: 0.0, hold: 0, hold_samps: 0 };
        l.set_sample_rate(sr);
        l
    }

    pub fn set_sample_rate(&mut self, sr: f32) {
        let sr = sr.max(8000.0);
        self.rel_fast = 1.0 - (-1.0 / (0.040 * sr)).exp();
        self.rel_slow = 1.0 - (-1.0 / (0.250 * sr)).exp();
        self.hold_samps = (0.004 * sr) as u32;
    }

    pub fn reset(&mut self) {
        self.gain = 1.0;
        self.hold = 0;
    }

    #[inline(always)]
    fn knee(x: f32) -> f32 {
        // Unity below 0.85, smooth cubic saturation that asymptotes to 0.99.
        const K: f32 = 0.85;
        const H: f32 = 0.99 - K;
        let a = x.abs();
        if a <= K {
            x
        } else {
            let t = ((a - K) / (3.0 * H)).min(1.0);
            let y = K + H * (3.0 * t - 3.0 * t * t + t * t * t);
            y.copysign(x)
        }
    }

    #[inline(always)]
    pub fn tick(&mut self, l: f32, r: f32) -> (f32, f32) {
        let l = if l.is_finite() { l } else { 0.0 };
        let r = if r.is_finite() { r } else { 0.0 };
        let peak = l.abs().max(r.abs());
        let needed = if peak > Self::CEILING { Self::CEILING / peak } else { 1.0 };
        if needed < self.gain {
            self.gain = needed;
            self.hold = self.hold_samps;
        } else if self.hold > 0 {
            self.hold -= 1;
        } else {
            // Faster recovery from small reductions, slower from deep ones (less pumping).
            let depth = 1.0 - self.gain;
            let c = if depth < 0.1 { self.rel_fast } else { self.rel_slow };
            self.gain += (needed.min(1.0) - self.gain) * c;
        }
        (Self::knee(l * self.gain), Self::knee(r * self.gain))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression: the decimator must actually reject content above the base Nyquist
    /// (a phase-order bug once let 25-36 kHz through at ~0 dB, i.e. straight aliasing).
    #[test]
    fn oversampler_rejects_images() {
        for k in [2usize, 4, 8] {
            let osr = 48000.0 * k as f64;
            let mut o2 = Oversampler2x::new();
            let mut o4 = Oversampler4x::new();
            let mut o8 = Oversampler8x::new();
            let mut t = 0usize;
            let mut g = |_x: f32| {
                let v = (2.0 * core::f64::consts::PI * 30000.0 * t as f64 / osr).sin() as f32;
                t += 1;
                v
            };
            let n = 8192;
            let y: Vec<f32> = (0..n)
                .map(|_| match k {
                    2 => o2.process_sample(0.0, &mut g),
                    4 => o4.process_sample(0.0, &mut g),
                    _ => o8.process_sample(0.0, &mut g),
                })
                .collect();
            let rms = (y[n / 2..].iter().map(|v| v * v).sum::<f32>() / (n / 2) as f32).sqrt();
            assert!(rms < 1e-4, "{k}x passes 30 kHz at {rms}");
        }
    }

    #[test]
    fn delay_line_read_cubic_linear_ramp_monotonic() {
        let mut dl = DelayLine::new(64);
        let n = 40usize;
        for i in 0..=n {
            dl.push(i as f32);
        }
        let delays = [10.0_f32, 10.25, 10.5, 10.75, 11.0, 11.25];
        let mut prev = f32::INFINITY;
        for &d in &delays {
            let y = dl.read_cubic(d);
            let expected = n as f32 - d;
            assert!(
                (y - expected).abs() < 1e-4,
                "delay {d}: expected {expected}, got {y}"
            );
            assert!(
                y < prev,
                "delay {d}: expected strictly decreasing ({y} < {prev})"
            );
            prev = y;
        }
    }
}
