//! 5-Domain Analog Hardware Wear (Mint -> Vintage), matching PMS's signature aging system.
//! Bit-identical passthrough when all wear domains are `0.0`.

use crate::dsp::{flush_denormal, DcBlocker};

#[derive(Debug, Clone, Copy)]
pub struct AnalogWear {
    /// Global wear amount 0.0 (Mint) .. 1.0 (Vintage)
    pub amount: f32,
    /// Capacitor/resistor tolerance drift
    pub drift: f32,
    /// Tube emission / transformer saturation bias
    pub tube_age: f32,
    /// Tape oxide / BBD high-frequency rolloff
    pub oxide: f32,
    /// Analog thermal noise + 60 Hz chassis hum
    pub noise: f32,
    rng: u32,
    hum_phase: f32,
    drift_phase_l: f32,
    drift_phase_r: f32,
    oxide_lp_l: f32,
    oxide_lp_r: f32,
    dc_l: DcBlocker,
    dc_r: DcBlocker,
    sr: f32,
}

impl Default for AnalogWear {
    fn default() -> Self {
        Self::new(48000.0)
    }
}

impl AnalogWear {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        Self {
            amount: 0.0,
            drift: 0.0,
            tube_age: 0.0,
            oxide: 0.0,
            noise: 0.0,
            rng: 0x564F_4C54,
            hum_phase: 0.0,
            drift_phase_l: 0.7,
            drift_phase_r: 2.3,
            oxide_lp_l: 0.0,
            oxide_lp_r: 0.0,
            dc_l: DcBlocker::new(sr),
            dc_r: DcBlocker::new(sr),
            sr,
        }
    }

    pub fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.dc_l.set_sample_rate(self.sr);
        self.dc_r.set_sample_rate(self.sr);
    }

    pub fn reset(&mut self) {
        self.hum_phase = 0.0;
        self.drift_phase_l = 0.7;
        self.drift_phase_r = 2.3;
        self.oxide_lp_l = 0.0;
        self.oxide_lp_r = 0.0;
        self.dc_l.reset();
        self.dc_r.reset();
    }

    pub fn set_global(&mut self, amt: f32) {
        let a = amt.clamp(0.0, 1.0);
        self.amount = a;
        self.drift = a;
        self.tube_age = a;
        self.oxide = a;
        self.noise = a;
    }

    #[inline(always)]
    fn next_noise(&mut self) -> f32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        ((x as i32) as f32) * (1.0 / 2147483648.0)
    }

    pub fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        if self.amount <= 1e-6
            && self.drift <= 1e-6
            && self.tube_age <= 1e-6
            && self.oxide <= 1e-6
            && self.noise <= 1e-6
        {
            return;
        }
        let n = left.len().min(right.len());
        let sr = self.sr;
        let hum_inc = core::f32::consts::TAU * 60.0 / sr;
        let noise_amp = self.noise * self.noise * 0.0008;
        let hum_amp = self.noise * 0.00035;

        // Slow zero-alloc thermal bias/gain drift (independent L/R component tolerances)
        let drift_amt = self.drift.clamp(0.0, 1.0);
        let drift_inc_l = core::f32::consts::TAU * 0.17 / sr;
        let drift_inc_r = core::f32::consts::TAU * 0.23 / sr;

        // True even-harmonic warm bias (x + k * x^2) followed by DC blocker
        let tube_amt = self.tube_age.clamp(0.0, 1.0);
        let asym = tube_amt * 0.08;

        // Subtle HF shelf/damping rolloff (tape oxide / BBD high-frequency loss)
        let oxide_amt = self.oxide.clamp(0.0, 1.0);
        let oxide_a = (-core::f32::consts::TAU * 3500.0 / sr).exp();
        let oxide_b = 1.0 - oxide_a;
        let oxide_depth = oxide_amt * 0.65;

        for i in 0..n {
            let mut l = left[i];
            let mut r = right[i];

            if self.noise > 1e-6 {
                self.hum_phase += hum_inc;
                if self.hum_phase >= core::f32::consts::TAU {
                    self.hum_phase -= core::f32::consts::TAU;
                }
                let hum = self.hum_phase.sin() * hum_amp;
                l += self.next_noise() * noise_amp + hum;
                r += self.next_noise() * noise_amp + hum;
            }

            if drift_amt > 1e-6 {
                self.drift_phase_l += drift_inc_l;
                if self.drift_phase_l >= core::f32::consts::TAU {
                    self.drift_phase_l -= core::f32::consts::TAU;
                }
                self.drift_phase_r += drift_inc_r;
                if self.drift_phase_r >= core::f32::consts::TAU {
                    self.drift_phase_r -= core::f32::consts::TAU;
                }
                let gain_l = 1.0 + drift_amt * 0.035 * self.drift_phase_l.sin();
                let gain_r = 1.0 + drift_amt * 0.035 * self.drift_phase_r.sin();
                l *= gain_l;
                r *= gain_r;
            }

            if tube_amt > 1e-6 {
                let lc = l.clamp(-2.0, 2.0);
                let rc = r.clamp(-2.0, 2.0);
                l = self.dc_l.tick(l + asym * lc * lc);
                r = self.dc_r.tick(r + asym * rc * rc);
            }

            if oxide_amt > 1e-6 {
                self.oxide_lp_l = flush_denormal(oxide_b * l + oxide_a * self.oxide_lp_l);
                self.oxide_lp_r = flush_denormal(oxide_b * r + oxide_a * self.oxide_lp_r);
                l += (self.oxide_lp_l - l) * oxide_depth;
                r += (self.oxide_lp_r - r) * oxide_depth;
            }

            left[i] = l;
            right[i] = r;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn goertzel_amp(buf: &[f32], freq_hz: f32, sr: f32) -> f32 {
        let n = buf.len();
        let w = core::f32::consts::TAU * freq_hz / sr;
        let (mut re, mut im, mut w_sum) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (i, &s) in buf.iter().enumerate() {
            let win = 0.5 - 0.5 * (core::f64::consts::TAU * i as f64 / n as f64).cos();
            let sw = (s as f64) * win;
            let ang = (w as f64) * (i as f64);
            re += sw * ang.cos();
            im += sw * ang.sin();
            w_sum += win;
        }
        (2.0 * (re * re + im * im).sqrt() / w_sum.max(1e-12)) as f32
    }

    #[test]
    fn wear_zero_is_bit_identical_passthrough() {
        let mut wear = AnalogWear::new(48000.0);
        let orig: Vec<f32> = (0..256).map(|i| (i as f32 * 0.13).sin() * 0.5).collect();
        let mut l = orig.clone();
        let mut r = orig.clone();
        wear.process(&mut l, &mut r);
        assert_eq!(l, orig);
        assert_eq!(r, orig);
    }

    #[test]
    fn wear_drift_oxide_and_even_h2_with_low_dc() {
        let sr = 48000.0_f32;
        let n = 24000usize; // 0.5 s

        // 1. Drift: slow thermal gain drift modulates L & R independently from unity
        let mut drift_wear = AnalogWear::new(sr);
        drift_wear.drift = 1.0;
        let mut dl = vec![0.5_f32; n];
        let mut dr = vec![0.5_f32; n];
        drift_wear.process(&mut dl, &mut dr);
        let max_l_dev = dl.iter().map(|&x| (x - 0.5).abs()).fold(0.0_f32, f32::max);
        let lr_diff = dl
            .iter()
            .zip(dr.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_l_dev > 0.005, "drift should modulate gain, got max_dev={max_l_dev}");
        assert!(lr_diff > 0.005, "drift should differ between L/R tolerances, got lr_diff={lr_diff}");

        // 2. Oxide: attenuates high frequencies (10 kHz) more than low/mid frequencies (500 Hz)
        let mut oxide_wear = AnalogWear::new(sr);
        oxide_wear.oxide = 1.0;
        let mut lo_l: Vec<f32> = (0..4096)
            .map(|i| (core::f32::consts::TAU * 500.0 * i as f32 / sr).sin() * 0.5)
            .collect();
        let mut lo_r = lo_l.clone();
        oxide_wear.process(&mut lo_l, &mut lo_r);
        let lo_rms = (lo_l[1024..].iter().map(|&x| x * x).sum::<f32>() / 3072.0).sqrt();

        oxide_wear.reset();
        let mut hi_l: Vec<f32> = (0..4096)
            .map(|i| (core::f32::consts::TAU * 10000.0 * i as f32 / sr).sin() * 0.5)
            .collect();
        let mut hi_r = hi_l.clone();
        oxide_wear.process(&mut hi_l, &mut hi_r);
        let hi_rms = (hi_l[1024..].iter().map(|&x| x * x).sum::<f32>() / 3072.0).sqrt();
        assert!(
            hi_rms < lo_rms * 0.75,
            "oxide should roll off 10 kHz relative to 500 Hz: hi_rms={hi_rms}, lo_rms={lo_rms}"
        );

        // 3. Tube age: measurable H2 even-harmonic generation with DC < -70 dBFS
        let mut tube_wear = AnalogWear::new(sr);
        tube_wear.tube_age = 1.0;
        let f0 = 1000.0_f32;
        let mut tl: Vec<f32> = (0..n)
            .map(|i| (core::f32::consts::TAU * f0 * i as f32 / sr).sin() * 0.5)
            .collect();
        let mut tr = tl.clone();
        tube_wear.process(&mut tl, &mut tr);

        // Measure steady-state second half (after DC blocker settles)
        let steady = &tl[n / 2..];
        let h1 = goertzel_amp(steady, f0, sr);
        let h2 = goertzel_amp(steady, 2.0 * f0, sr);
        let h3 = goertzel_amp(steady, 3.0 * f0, sr);
        let mean_dc = (steady.iter().map(|&x| x as f64).sum::<f64>() / steady.len() as f64).abs();
        let dc_db = 20.0 * mean_dc.max(1e-12).log10();

        assert!(h1 > 0.45, "fundamental should remain strong: h1={h1}");
        assert!(
            h2 > h1 * 0.01,
            "tube_age should generate measurable H2 even harmonic: h2={h2}, h1={h1}"
        );
        assert!(
            h2 > h3 * 5.0,
            "even-harmonic bias should dominate odd H3: h2={h2}, h3={h3}"
        );
        assert!(
            dc_db < -70.0,
            "DC offset after DcBlocker must be < -70 dBFS, got {dc_db:.2} dBFS"
        );
    }
}
