//! Core DSP primitives for physical modeling synthesis (f64 internal precision
//! where filter stability matters, f32 I/O).

use std::f64::consts::PI;

pub const TWO_PI: f64 = 2.0 * PI;

#[inline]
pub fn midi_to_hz(note: f64) -> f64 {
    440.0 * ((note - 69.0) / 12.0).exp2()
}

/// Power-of-two ring-buffer delay line with 4-point cubic Lagrange
/// fractional-delay interpolation (smooth under vibrato/portamento and far less
/// high-frequency loss than linear interpolation).
#[derive(Clone)]
pub struct DelayLine {
    buf: Vec<f64>,
    mask: usize,
    write_pos: usize,
}

impl DelayLine {
    pub fn new(min_len: usize) -> Self {
        let len = (min_len + 8).next_power_of_two();
        Self {
            buf: vec![0.0; len],
            mask: len - 1,
            write_pos: 0,
        }
    }

    pub fn clear(&mut self) {
        self.buf.fill(0.0);
        self.write_pos = 0;
    }

    #[inline]
    pub fn write(&mut self, x: f64) {
        self.buf[self.write_pos] = x;
        self.write_pos = (self.write_pos + 1) & self.mask;
    }

    /// Read at fractional delay `d >= 1.0` samples behind the most recently
    /// written sample (where `d = 1.0` is the last written sample).
    #[inline]
    pub fn read_cubic(&self, d: f64) -> f64 {
        let d = d.clamp(1.0, (self.mask - 4) as f64);
        let d_int = d.floor() as usize;
        let frac = d - d_int as f64;

        // Sample indices around (write_pos - d_int):
        // y0 = z^-(d_int - 1), y1 = z^-d_int, y2 = z^-(d_int + 1), y3 = z^-(d_int + 2)
        // We interpolate at t = frac in [0, 1) between y1 (t=0) and y2 (t=1).
        let i1 = self.write_pos.wrapping_sub(d_int) & self.mask;
        let i0 = (i1 + 1) & self.mask;
        let i2 = i1.wrapping_sub(1) & self.mask;
        let i3 = i1.wrapping_sub(2) & self.mask;

        let y0 = self.buf[i0];
        let y1 = self.buf[i1];
        let y2 = self.buf[i2];
        let y3 = self.buf[i3];

        // 4-point, 3rd-order Lagrange interpolation (t in [0, 1] between y1 and y2)
        let c0 = y1;
        let c1 = y2 - (1.0 / 3.0) * y0 - 0.5 * y1 - (1.0 / 6.0) * y3;
        let c2 = 0.5 * (y0 + y2) - y1;
        let c3 = (1.0 / 6.0) * (y3 - y0) + 0.5 * (y1 - y2);
        ((c3 * frac + c2) * frac + c1) * frac + c0
    }

    /// Read at fractional delay using linear interpolation (useful for very
    /// short delays < 2 samples).
    #[inline]
    pub fn read_linear(&self, d: f64) -> f64 {
        let d = d.clamp(1.0, (self.mask - 2) as f64);
        let d_int = d.floor() as usize;
        let frac = d - d_int as f64;
        let i1 = self.write_pos.wrapping_sub(d_int) & self.mask;
        let i2 = i1.wrapping_sub(1) & self.mask;
        self.buf[i1] * (1.0 - frac) + self.buf[i2] * frac
    }
}

/// First-order lowpass filter y[n] = (1 - a) * x[n] + a * y[n - 1]
#[derive(Clone, Copy, Default)]
pub struct OnePole {
    a: f64,
    y1: f64,
}

impl OnePole {
    pub fn new() -> Self {
        Self { a: 0.0, y1: 0.0 }
    }

    pub fn set_cutoff(&mut self, fs: f64, fc: f64) {
        let fc = fc.clamp(10.0, fs * 0.48);
        self.a = (-TWO_PI * fc / fs).exp();
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        self.y1 = (1.0 - self.a) * x + self.a * self.y1;
        self.y1
    }

    /// Approximate phase delay in samples at frequency `f0`.
    pub fn phase_delay(&self, fs: f64, f0: f64) -> f64 {
        let w = TWO_PI * f0 / fs;
        if w < 1e-6 {
            return self.a / (1.0 - self.a).max(1e-6);
        }
        // H(e^jw) = (1 - a) / (1 - a e^-jw)
        let re = 1.0 - self.a * w.cos();
        let im = self.a * w.sin();
        let phase = im.atan2(re); // positive delay angle
        phase / w
    }

    pub fn reset(&mut self) {
        self.y1 = 0.0;
    }
}

/// First-order allpass filter for string stiffness dispersion:
/// H(z) = (a + z^-1) / (1 + a z^-1)
#[derive(Clone, Copy, Default)]
pub struct Allpass1 {
    a: f64,
    x1: f64,
    y1: f64,
}

impl Allpass1 {
    pub fn new(a: f64) -> Self {
        Self {
            a: a.clamp(-0.98, 0.98),
            x1: 0.0,
            y1: 0.0,
        }
    }

    pub fn set_coeff(&mut self, a: f64) {
        self.a = a.clamp(-0.98, 0.98);
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let y = self.a * x + self.x1 - self.a * self.y1;
        self.x1 = x;
        self.y1 = y;
        y
    }

    pub fn phase_delay(&self, fs: f64, f0: f64) -> f64 {
        let w = TWO_PI * f0 / fs;
        if w < 1e-6 {
            return (1.0 - self.a) / (1.0 + self.a).max(1e-6);
        }
        // H(e^jw) = (a + e^-jw) / (1 + a e^-jw)
        let num_re = self.a + w.cos();
        let num_im = -w.sin();
        let den_re = 1.0 + self.a * w.cos();
        let den_im = -self.a * w.sin();
        let num_ang = num_im.atan2(num_re);
        let den_ang = den_im.atan2(den_re);
        let mut phi = -(num_ang - den_ang);
        while phi < 0.0 {
            phi += TWO_PI;
        }
        phi / w
    }

    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }
}

/// High-precision DC blocker: y[n] = x[n] - x[n-1] + r * y[n-1]
#[derive(Clone, Copy)]
pub struct DcBlocker {
    r: f64,
    x1: f64,
    y1: f64,
}

impl DcBlocker {
    pub fn new(fs: f64, fc: f64) -> Self {
        let r = (1.0 - TWO_PI * fc / fs).clamp(0.95, 0.9999);
        Self { r, x1: 0.0, y1: 0.0 }
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let y = x - self.x1 + self.r * self.y1;
        self.x1 = x;
        self.y1 = y;
        y
    }

    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }
}

/// Direct Form II Transposed biquad in f64.
#[derive(Clone, Copy, Default)]
pub struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    pub fn bypass() -> Self {
        Self {
            b0: 1.0,
            ..Default::default()
        }
    }

    /// Constant-0-dB-peak bandpass resonator (ideal for modal body synthesis).
    pub fn bandpass_peak(fs: f64, f0: f64, q: f64) -> Self {
        let f0 = f0.clamp(20.0, fs * 0.48);
        let q = q.max(0.25);
        let w0 = TWO_PI * f0 / fs;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    pub fn lowpass(fs: f64, f0: f64, q: f64) -> Self {
        let f0 = f0.clamp(20.0, fs * 0.48);
        let q = q.max(0.25);
        let w0 = TWO_PI * f0 / fs;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 - cos_w0) * 0.5) / a0,
            b1: (1.0 - cos_w0) / a0,
            b2: ((1.0 - cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    pub fn highpass(fs: f64, f0: f64, q: f64) -> Self {
        let f0 = f0.clamp(4.0, fs * 0.48);
        let q = q.max(0.25);
        let w0 = TWO_PI * f0 / fs;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cos_w0) * 0.5) / a0,
            b1: -(1.0 + cos_w0) / a0,
            b2: ((1.0 + cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    pub fn peaking(fs: f64, f0: f64, q: f64, gain_db: f64) -> Self {
        let f0 = f0.clamp(20.0, fs * 0.48);
        let q = q.max(0.25);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = TWO_PI * f0 / fs;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha / a;
        Self {
            b0: (1.0 + alpha * a) / a0,
            b1: (-2.0 * cos_w0) / a0,
            b2: (1.0 - alpha * a) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha / a) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    pub fn high_shelf(fs: f64, f0: f64, slope: f64, gain_db: f64) -> Self {
        let f0 = f0.clamp(20.0, fs * 0.48);
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = TWO_PI * f0 / fs;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 * 0.5 * ((a + 1.0 / a) * (1.0 / slope.max(0.1) - 1.0) + 2.0).max(0.01).sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        Self {
            b0: (a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha)) / a0,
            b1: (-2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)) / a0,
            b2: (a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha)) / a0,
            a1: (2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)) / a0,
            a2: ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    /// Approximate phase delay at `f0` in samples.
    pub fn phase_delay(&self, fs: f64, f0: f64) -> f64 {
        let w = TWO_PI * f0 / fs;
        if w < 1e-6 {
            return 0.0;
        }
        let c1 = w.cos();
        let s1 = w.sin();
        let c2 = (2.0 * w).cos();
        let s2 = (2.0 * w).sin();
        let num_re = self.b0 + self.b1 * c1 + self.b2 * c2;
        let num_im = -(self.b1 * s1 + self.b2 * s2);
        let den_re = 1.0 + self.a1 * c1 + self.a2 * c2;
        let den_im = -(self.a1 * s1 + self.a2 * s2);
        let mut phi = den_im.atan2(den_re) - num_im.atan2(num_re);
        while phi < -PI {
            phi += TWO_PI;
        }
        while phi > PI {
            phi -= TWO_PI;
        }
        phi / w
    }

    /// Update filter coefficients from `other` while preserving internal filter
    /// state (`z1`, `z2`) so real-time frequency/EQ changes never click or crunch!
    #[inline]
    pub fn set_coeffs_from(&mut self, other: Biquad) {
        self.b0 = other.b0;
        self.b1 = other.b1;
        self.b2 = other.b2;
        self.a1 = other.a1;
        self.a2 = other.a2;
    }

    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// Fast deterministic xorshift64* PRNG.
#[derive(Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in [-1, 1]
    #[inline]
    pub fn next_bipolar(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u * 2.0 - 1.0
    }

    /// Uniform in [0, 1)
    #[inline]
    pub fn next_unipolar(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Paul Kellet pink noise generator.
#[derive(Clone)]
pub struct PinkNoise {
    rng: Rng,
    b0: f64,
    b1: f64,
    b2: f64,
    b3: f64,
    b4: f64,
    b5: f64,
    b6: f64,
}

impl PinkNoise {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: Rng::new(seed),
            b0: 0.0,
            b1: 0.0,
            b2: 0.0,
            b3: 0.0,
            b4: 0.0,
            b5: 0.0,
            b6: 0.0,
        }
    }

    #[inline]
    pub fn next(&mut self) -> f64 {
        let w = self.rng.next_bipolar();
        self.b0 = 0.99886 * self.b0 + w * 0.0555179;
        self.b1 = 0.99332 * self.b1 + w * 0.0750759;
        self.b2 = 0.96900 * self.b2 + w * 0.1538520;
        self.b3 = 0.86650 * self.b3 + w * 0.3104856;
        self.b4 = 0.55000 * self.b4 + w * 0.5329522;
        self.b5 = -0.7616 * self.b5 - w * 0.0168980;
        let out = self.b0 + self.b1 + self.b2 + self.b3 + self.b4 + self.b5 + self.b6 + w * 0.5362;
        self.b6 = w * 0.115926;
        out * 0.11
    }
}

/// 2x downsampler using a cascaded 4th-order Butterworth lowpass at 0.42 * fs_out.
#[derive(Clone)]
pub struct Decimator2x {
    lp1: Biquad,
    lp2: Biquad,
}

impl Decimator2x {
    pub fn new(fs_in: f64) -> Self {
        let fc = fs_in * 0.21;
        Self {
            lp1: Biquad::lowpass(fs_in, fc, 0.5411961),
            lp2: Biquad::lowpass(fs_in, fc, 1.3065630),
        }
    }

    #[inline]
    pub fn decimate(&mut self, s0: f64, s1: f64) -> f64 {
        let _ = self.lp2.process(self.lp1.process(s0));
        self.lp2.process(self.lp1.process(s1))
    }

    pub fn reset(&mut self) {
        self.lp1.reset();
        self.lp2.reset();
    }
}

/// In-place radix-2 Cooley-Tukey FFT. `re.len()` must be a power of two.
pub fn fft_in_place(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);

    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2;
    while len <= n {
        let ang = -TWO_PI / (len as f64);
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let half = len >> 1;
        for i in (0..n).step_by(len) {
            let mut w_re = 1.0;
            let mut w_im = 0.0;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_w_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
            }
        }
        len <<= 1;
    }
}
