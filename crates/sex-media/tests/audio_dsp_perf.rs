// SPDX-License-Identifier: GPL-3.0-only
//! Parity tests and `--release` micro-benchmarks for `sex_media::audio_dsp`
//! against a verbatim `origin/master` oracle implementation.

extern crate alloc;
#[allow(dead_code)]
#[path = "../src/audio_dsp.rs"]
mod audio_dsp;

use core::hint::black_box;
use std::time::Instant;

use audio_dsp::{
    float_to_i16_soft_limited, AudioDsp, AudioDspConfig, EqPreset, DEFAULT_SAMPLE_RATE,
};

/// Verbatim `origin/master` (`55cd038d4`) reference implementation.
mod oracle {
    const PI: f32 = core::f32::consts::PI;
    const HALF_PI: f32 = core::f32::consts::FRAC_PI_2;
    const LIMITER_KNEE: f32 = 0.84;

    const DB_QUARTER_AMP: [f32; 25] = [
        0.50118723, 0.53088444, 0.56234133, 0.59566214, 0.63095734,
        0.66834392, 0.70794578, 0.74989421, 0.79432823, 0.84139514,
        0.89125094, 0.94406088, 1.00000000, 1.05925373, 1.12201845,
        1.18850223, 1.25892541, 1.33352143, 1.41253754, 1.49623566,
        1.58489319, 1.67880402, 1.77827941, 1.88364909, 1.99526231,
    ];

    #[derive(Clone, Copy, Debug)]
    struct BiquadCoeffs {
        b0: f32,
        b1: f32,
        b2: f32,
        a1: f32,
        a2: f32,
        bypass: bool,
    }

    impl Default for BiquadCoeffs {
        fn default() -> Self {
            Self { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0, bypass: true }
        }
    }

    #[derive(Clone, Copy, Debug, Default)]
    struct BiquadState {
        z1: [f32; 2],
        z2: [f32; 2],
    }

    impl BiquadState {
        #[inline]
        fn reset(&mut self) {
            self.z1 = [0.0; 2];
            self.z2 = [0.0; 2];
        }

        #[inline]
        fn tick(&mut self, ch: usize, x: f32, c: &BiquadCoeffs) -> f32 {
            if c.bypass {
                return x;
            }
            let y = c.b0 * x + self.z1[ch];
            self.z1[ch] = c.b1 * x - c.a1 * y + self.z2[ch];
            self.z2[ch] = c.b2 * x - c.a2 * y;
            y
        }
    }

    #[derive(Clone, Debug)]
    pub struct OracleDsp {
        sample_rate: u32,
        cfg: super::AudioDspConfig,
        target_gain: f32,
        current_gain: f32,
        bass: BiquadCoeffs,
        voice: BiquadCoeffs,
        treble: BiquadCoeffs,
        bass_state: BiquadState,
        voice_state: BiquadState,
        treble_state: BiquadState,
        env: f32,
        drc_attack: f32,
        drc_release: f32,
    }

    impl OracleDsp {
        pub fn new(sample_rate: u32, config: super::AudioDspConfig) -> Self {
            let sr = sample_rate.clamp(8_000, 192_000);
            let cfg = config.normalized();
            let gain = cfg.boost_percent as f32 * 0.01;
            let mut dsp = Self {
                sample_rate: sr,
                cfg,
                target_gain: gain,
                current_gain: gain,
                bass: BiquadCoeffs::default(),
                voice: BiquadCoeffs::default(),
                treble: BiquadCoeffs::default(),
                bass_state: BiquadState::default(),
                voice_state: BiquadState::default(),
                treble_state: BiquadState::default(),
                env: 0.0,
                drc_attack: one_pole_coeff(sr, 0.012),
                drc_release: one_pole_coeff(sr, 0.180),
            };
            dsp.rebuild_filters();
            dsp
        }

        pub fn set_config(&mut self, config: super::AudioDspConfig) {
            let next = config.normalized();
            let filters_changed = next.bass_db != self.cfg.bass_db
                || next.voice_db != self.cfg.voice_db
                || next.treble_db != self.cfg.treble_db;
            if (next.bass_db == 0) != (self.cfg.bass_db == 0) { self.bass_state.reset(); }
            if (next.voice_db == 0) != (self.cfg.voice_db == 0) { self.voice_state.reset(); }
            if (next.treble_db == 0) != (self.cfg.treble_db == 0) { self.treble_state.reset(); }
            self.cfg = next;
            self.target_gain = next.boost_percent as f32 * 0.01;
            if filters_changed {
                self.rebuild_filters();
            }
        }

        fn rebuild_filters(&mut self) {
            let fs = self.sample_rate as f32;
            self.bass = design_low_shelf(fs, 100.0, self.cfg.bass_db);
            self.voice = design_peaking(fs, 1800.0, 0.85, self.cfg.voice_db);
            self.treble = design_high_shelf(fs, 7500.0, self.cfg.treble_db);
        }

        pub fn process_stereo_frames(&mut self, frames: &mut [[i16; 2]]) {
            if frames.is_empty() {
                return;
            }
            if self.cfg.is_identity() && abs_f32(self.current_gain - 1.0) < 1e-5 {
                self.current_gain = 1.0;
                return;
            }

            let gain_step = (self.target_gain - self.current_gain) / (frames.len() as f32);
            let eq_active = !self.bass.bypass || !self.voice.bypass || !self.treble.bypass;
            let drc_active = self.cfg.dialogue_drc;

            for frame in frames.iter_mut() {
                self.current_gain += gain_step;
                let mut l = frame[0] as f32 * (1.0 / 32768.0);
                let mut r = frame[1] as f32 * (1.0 / 32768.0);

                if eq_active {
                    l = self.bass_state.tick(0, l, &self.bass);
                    l = self.voice_state.tick(0, l, &self.voice);
                    l = self.treble_state.tick(0, l, &self.treble);

                    r = self.bass_state.tick(1, r, &self.bass);
                    r = self.voice_state.tick(1, r, &self.voice);
                    r = self.treble_state.tick(1, r, &self.treble);
                }

                let mut gain = self.current_gain;
                if drc_active {
                    gain *= self.compute_drc_gain(l, r);
                }

                frame[0] = float_to_i16_soft_limited(l * gain);
                frame[1] = float_to_i16_soft_limited(r * gain);
            }
            self.current_gain = self.target_gain;
        }

        pub fn process_interleaved_i16(&mut self, samples: &mut [i16], channels: usize) {
            if samples.is_empty() || (channels != 1 && channels != 2) {
                return;
            }
            if self.cfg.is_identity() && abs_f32(self.current_gain - 1.0) < 1e-5 {
                self.current_gain = 1.0;
                return;
            }
            let n_frames = samples.len() / channels;
            if n_frames == 0 {
                return;
            }
            let gain_step = (self.target_gain - self.current_gain) / (n_frames as f32);
            let eq_active = !self.bass.bypass || !self.voice.bypass || !self.treble.bypass;
            let drc_active = self.cfg.dialogue_drc;

            if channels == 2 {
                for pair in samples.chunks_exact_mut(2) {
                    self.current_gain += gain_step;
                    let mut l = pair[0] as f32 * (1.0 / 32768.0);
                    let mut r = pair[1] as f32 * (1.0 / 32768.0);
                    if eq_active {
                        l = self.treble_state.tick(0, self.voice_state.tick(0, self.bass_state.tick(0, l, &self.bass), &self.voice), &self.treble);
                        r = self.treble_state.tick(1, self.voice_state.tick(1, self.bass_state.tick(1, r, &self.bass), &self.voice), &self.treble);
                    }
                    let mut gain = self.current_gain;
                    if drc_active {
                        gain *= self.compute_drc_gain(l, r);
                    }
                    pair[0] = float_to_i16_soft_limited(l * gain);
                    pair[1] = float_to_i16_soft_limited(r * gain);
                }
            } else {
                for s in samples.iter_mut() {
                    self.current_gain += gain_step;
                    let mut x = *s as f32 * (1.0 / 32768.0);
                    if eq_active {
                        x = self.treble_state.tick(0, self.voice_state.tick(0, self.bass_state.tick(0, x, &self.bass), &self.voice), &self.treble);
                    }
                    let mut gain = self.current_gain;
                    if drc_active {
                        gain *= self.compute_drc_gain(x, x);
                    }
                    *s = float_to_i16_soft_limited(x * gain);
                }
            }
            self.current_gain = self.target_gain;
        }

        pub fn downmix_surround_to_stereo(
            &mut self,
            interleaved_src: &[i16],
            channels: usize,
            out_frames: &mut [[i16; 2]],
        ) -> usize {
            if channels == 0 {
                return 0;
            }
            let count = (interleaved_src.len() / channels).min(out_frames.len());
            const INV_I16: f32 = 1.0 / 32768.0;
            for (i, out) in out_frames[..count].iter_mut().enumerate() {
                let base = i * channels;
                let (l, r) = match channels {
                    1 => {
                        let m = interleaved_src[base];
                        (m, m)
                    }
                    2 => (interleaved_src[base], interleaved_src[base + 1]),
                    6 => {
                        let fl = interleaved_src[base] as f32 * INV_I16;
                        let fr = interleaved_src[base + 1] as f32 * INV_I16;
                        let fc = interleaved_src[base + 2] as f32 * INV_I16;
                        let lfe = interleaved_src[base + 3] as f32 * INV_I16;
                        let bl = interleaved_src[base + 4] as f32 * INV_I16;
                        let br = interleaved_src[base + 5] as f32 * INV_I16;
                        let center_lfe = fc * 1.02 + lfe * 0.22;
                        let dl = (fl * 0.82 + center_lfe + bl * 0.50) * 0.54;
                        let dr = (fr * 0.82 + center_lfe + br * 0.50) * 0.54;
                        (float_to_i16_soft_limited(dl), float_to_i16_soft_limited(dr))
                    }
                    8 => {
                        let fl = interleaved_src[base] as f32 * INV_I16;
                        let fr = interleaved_src[base + 1] as f32 * INV_I16;
                        let fc = interleaved_src[base + 2] as f32 * INV_I16;
                        let lfe = interleaved_src[base + 3] as f32 * INV_I16;
                        let bl = interleaved_src[base + 4] as f32 * INV_I16;
                        let br = interleaved_src[base + 5] as f32 * INV_I16;
                        let sl = interleaved_src[base + 6] as f32 * INV_I16;
                        let sr = interleaved_src[base + 7] as f32 * INV_I16;
                        let center_lfe = fc * 1.02 + lfe * 0.22;
                        let dl = (fl * 0.80 + center_lfe + (bl + sl) * 0.38) * 0.50;
                        let dr = (fr * 0.80 + center_lfe + (br + sr) * 0.38) * 0.50;
                        (float_to_i16_soft_limited(dl), float_to_i16_soft_limited(dr))
                    }
                    _ => {
                        let l = interleaved_src[base];
                        let r = interleaved_src[base + 1.min(channels - 1)];
                        (l, r)
                    }
                };
                *out = [l, r];
            }
            self.process_stereo_frames(&mut out_frames[..count]);
            count
        }

        #[inline]
        fn compute_drc_gain(&mut self, l: f32, r: f32) -> f32 {
            let peak = abs_f32(l).max(abs_f32(r));
            let coeff = if peak > self.env { self.drc_attack } else { self.drc_release };
            self.env += coeff * (peak - self.env);
            if self.env < 0.0020 {
                1.0
            } else if self.env < 0.12 {
                let gate_ramp = ((self.env - 0.0020) * (1.0 / 0.018)).clamp(0.0, 1.0);
                let lift = 1.0 + (0.12 - self.env) * (1.10 / 0.12);
                1.0 + gate_ramp * (lift - 1.0)
            } else if self.env > 0.50 {
                (0.50 + (self.env - 0.50) * 0.45) / self.env
            } else {
                1.0
            }
        }
    }

    #[inline]
    fn abs_f32(x: f32) -> f32 {
        f32::from_bits(x.to_bits() & 0x7fff_ffff)
    }

    #[inline]
    fn sqrt_f32(x: f32) -> f32 {
        if x <= 0.0 {
            return 0.0;
        }
        let mut y = f32::from_bits(0x1fbd_1df5 + (x.to_bits() >> 1));
        y = 0.5 * (y + x / y);
        y = 0.5 * (y + x / y);
        0.5 * (y + x / y)
    }

    #[inline]
    fn sin_cos_omega(w: f32) -> (f32, f32) {
        let w = w.clamp(0.0, PI);
        let (t, cos_sign) = if w > HALF_PI { (PI - w, -1.0f32) } else { (w, 1.0f32) };
        let t2 = t * t;
        let sin_t = t * (1.0 + t2 * (-1.0 / 6.0 + t2 * (1.0 / 120.0 + t2 * (-1.0 / 5040.0 + t2 * (1.0 / 362_880.0)))));
        let cos_t = 1.0 + t2 * (-0.5 + t2 * (1.0 / 24.0 + t2 * (-1.0 / 720.0 + t2 * (1.0 / 40_320.0))));
        (sin_t, cos_sign * cos_t)
    }

    #[inline]
    fn db_quarter_amp(db: i8) -> f32 {
        let idx = (db.clamp(-12, 12) + 12) as usize;
        DB_QUARTER_AMP[idx]
    }

    #[inline]
    fn one_pole_coeff(sample_rate: u32, tau_seconds: f32) -> f32 {
        let x = 1.0 / (sample_rate as f32 * tau_seconds).max(1.0);
        let x2 = x * x;
        let exp_neg = (1.0 - 0.5 * x + x2 * (1.0 / 12.0)) / (1.0 + 0.5 * x + x2 * (1.0 / 12.0));
        (1.0 - exp_neg).clamp(0.000_01, 1.0)
    }

    fn design_low_shelf(fs: f32, f0: f32, gain_db: i8) -> BiquadCoeffs {
        if gain_db == 0 {
            return BiquadCoeffs::default();
        }
        let a = db_quarter_amp(gain_db);
        let w0 = (2.0 * PI * f0 / fs).clamp(0.0005, PI * 0.92);
        let (sin_w0, cos_w0) = sin_cos_omega(w0);
        let two_sqrt_a_alpha = 2.0 * sqrt_f32(a) * (sin_w0 * 0.70710678);
        let ap1 = a + 1.0;
        let am1 = a - 1.0;
        let a0 = ap1 + am1 * cos_w0 + two_sqrt_a_alpha;
        let inv_a0 = 1.0 / a0;
        BiquadCoeffs {
            b0: a * (ap1 - am1 * cos_w0 + two_sqrt_a_alpha) * inv_a0,
            b1: 2.0 * a * (am1 - ap1 * cos_w0) * inv_a0,
            b2: a * (ap1 - am1 * cos_w0 - two_sqrt_a_alpha) * inv_a0,
            a1: -2.0 * (am1 + ap1 * cos_w0) * inv_a0,
            a2: (ap1 + am1 * cos_w0 - two_sqrt_a_alpha) * inv_a0,
            bypass: false,
        }
    }

    fn design_peaking(fs: f32, f0: f32, q: f32, gain_db: i8) -> BiquadCoeffs {
        if gain_db == 0 {
            return BiquadCoeffs::default();
        }
        let a = db_quarter_amp(gain_db);
        let w0 = (2.0 * PI * f0 / fs).clamp(0.0005, PI * 0.92);
        let (sin_w0, cos_w0) = sin_cos_omega(w0);
        let alpha = sin_w0 / (2.0 * q);
        let a0 = 1.0 + alpha / a;
        let inv_a0 = 1.0 / a0;
        BiquadCoeffs {
            b0: (1.0 + alpha * a) * inv_a0,
            b1: (-2.0 * cos_w0) * inv_a0,
            b2: (1.0 - alpha * a) * inv_a0,
            a1: (-2.0 * cos_w0) * inv_a0,
            a2: (1.0 - alpha / a) * inv_a0,
            bypass: false,
        }
    }

    fn design_high_shelf(fs: f32, f0: f32, gain_db: i8) -> BiquadCoeffs {
        if gain_db == 0 {
            return BiquadCoeffs::default();
        }
        let a = db_quarter_amp(gain_db);
        let w0 = (2.0 * PI * f0 / fs).clamp(0.0005, PI * 0.92);
        let (sin_w0, cos_w0) = sin_cos_omega(w0);
        let two_sqrt_a_alpha = 2.0 * sqrt_f32(a) * (sin_w0 * 0.70710678);
        let ap1 = a + 1.0;
        let am1 = a - 1.0;
        let a0 = ap1 - am1 * cos_w0 + two_sqrt_a_alpha;
        let inv_a0 = 1.0 / a0;
        BiquadCoeffs {
            b0: a * (ap1 + am1 * cos_w0 + two_sqrt_a_alpha) * inv_a0,
            b1: -2.0 * a * (am1 + ap1 * cos_w0) * inv_a0,
            b2: a * (ap1 + am1 * cos_w0 - two_sqrt_a_alpha) * inv_a0,
            a1: 2.0 * (am1 - ap1 * cos_w0) * inv_a0,
            a2: (ap1 - am1 * cos_w0 - two_sqrt_a_alpha) * inv_a0,
            bypass: false,
        }
    }

    #[inline]
    pub fn float_to_i16_soft_limited(x: f32) -> i16 {
        if x.is_nan() {
            return 0;
        }
        let ax = abs_f32(x);
        let y = if ax <= LIMITER_KNEE {
            x
        } else {
            let headroom = 1.0 - LIMITER_KNEE;
            let u = (ax - LIMITER_KNEE) / headroom;
            let shaped = if u >= 3.0 {
                1.0
            } else {
                let u2 = u * u;
                u * (27.0 + u2) / (27.0 + 9.0 * u2)
            };
            let mag = LIMITER_KNEE + headroom * shaped;
            if x < 0.0 { -mag } else { mag }
        };
        let scaled = y * 32767.0;
        let rounded = if scaled >= 0.0 { scaled + 0.5 } else { scaled - 0.5 };
        (rounded as i32).clamp(-32767, 32767) as i16
    }
}

fn lcg(state: &mut u64) -> i16 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*state >> 48) as i16
}

fn make_stereo_program(n: usize, seed: u64) -> Vec<[i16; 2]> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        // Mix of quiet room tone, dialogue-level waves, and sudden full-scale bursts
        let env = match (i / 512) % 4 {
            0 => 0.001, // below -54 dBFS noise gate
            1 => 0.06,  // quiet dialogue (upward lift)
            2 => 0.30,  // nominal deadzone
            _ => 0.95,  // loud transient / limiter + downward DRC
        };
        let l = (lcg(&mut s) as f32 * env) as i16;
        let r = (lcg(&mut s) as f32 * env) as i16;
        out.push([l, r]);
    }
    out
}

fn make_surround_program(frames: usize, channels: usize, seed: u64) -> Vec<i16> {
    let mut s = seed;
    let mut out = Vec::with_capacity(frames * channels);
    for i in 0..frames {
        let env = match (i / 512) % 4 {
            0 => 0.02,
            1 => 0.25,
            2 => 0.60,
            _ => 1.0,
        };
        for _ in 0..channels {
            out.push((lcg(&mut s) as f32 * env) as i16);
        }
    }
    out
}

fn max_diff_stereo(a: &[[i16; 2]], b: &[[i16; 2]]) -> i32 {
    assert_eq!(a.len(), b.len());
    let mut m = 0i32;
    for (x, y) in a.iter().zip(b.iter()) {
        m = m.max((x[0] as i32 - y[0] as i32).abs());
        m = m.max((x[1] as i32 - y[1] as i32).abs());
    }
    m
}

fn max_diff_i16(a: &[i16], b: &[i16]) -> i32 {
    assert_eq!(a.len(), b.len());
    let mut m = 0i32;
    for (x, y) in a.iter().zip(b.iter()) {
        m = m.max((*x as i32 - *y as i32).abs());
    }
    m
}

fn all_test_configs() -> Vec<AudioDspConfig> {
    let mut configs = Vec::new();
    let presets = [
        EqPreset::Flat,
        EqPreset::Projector,
        EqPreset::Dialogue,
        EqPreset::Cinema,
        EqPreset::Night,
    ];
    for &p in &presets {
        for &boost in &[50u16, 80, 100, 150, 200, 300] {
            let mut c = AudioDspConfig { boost_percent: boost, ..Default::default() };
            c.apply_preset(p);
            configs.push(c);
        }
    }
    // Single-band and two-band custom combinations, DRC on/off
    let custom_bands: &[(i8, i8, i8)] = &[
        (0, 0, 0),
        (5, 0, 0),
        (0, -6, 0),
        (0, 0, 7),
        (-4, 5, 0),
        (4, 0, -5),
        (0, 4, 6),
        (-8, 8, -8),
        (8, -8, 8),
    ];
    for &(b, v, t) in custom_bands {
        for &drc in &[false, true] {
            for &boost in &[50u16, 100, 200, 300] {
                configs.push(AudioDspConfig {
                    boost_percent: boost,
                    preset: EqPreset::Custom,
                    bass_db: b,
                    voice_db: v,
                    treble_db: t,
                    dialogue_drc: drc,
                });
            }
        }
    }
    configs
}

#[test]
fn parity_soft_limiter_edge_cases() {
    let specials = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        0.84,
        -0.84,
        0.8400001,
        -0.8400001,
        1.0,
        -1.0,
        1.32,
        -1.32,
        2.5,
        -2.5,
        10.0,
        -10.0,
    ];
    for &x in &specials {
        let got = float_to_i16_soft_limited(x);
        let exp = oracle::float_to_i16_soft_limited(x);
        assert_eq!(got, exp, "special float {x:?}: got {got}, exp {exp}");
    }
    // Dense sweep across [-3.0, 3.0]
    let mut max_err = 0i32;
    for i in -3000..=3000 {
        let x = i as f32 * 0.001;
        let got = float_to_i16_soft_limited(x);
        let exp = oracle::float_to_i16_soft_limited(x);
        let d = (got as i32 - exp as i32).abs();
        max_err = max_err.max(d);
    }
    assert!(max_err <= 1, "soft limiter sweep max_err={max_err}");
}

#[test]
fn parity_all_presets_ramps_edge_cases() {
    let base_program = make_stereo_program(2048, 0x1234_5678_9abc_def0);
    let silence = vec![[0i16; 2]; 512];
    let full_scale: Vec<[i16; 2]> = (0..512)
        .map(|i| if i & 1 == 0 { [i16::MAX, i16::MIN] } else { [i16::MIN, i16::MAX] })
        .collect();
    let len1 = vec![[12345i16, -23456i16]];

    for cfg in all_test_configs() {
        for &sr in &[44_100u32, DEFAULT_SAMPLE_RATE] {
            let mut got_dsp = AudioDsp::new(sr, cfg);
            let mut exp_dsp = oracle::OracleDsp::new(sr, cfg);

            for (name, input) in [
                ("empty", &[][..]),
                ("len1", &len1[..]),
                ("silence", &silence[..]),
                ("full_scale", &full_scale[..]),
                ("program", &base_program[..]),
            ] {
                let mut g = input.to_vec();
                let mut e = input.to_vec();
                got_dsp.process_stereo_frames(&mut g);
                exp_dsp.process_stereo_frames(&mut e);
                let d = max_diff_stereo(&g, &e);
                assert!(
                    d <= 1,
                    "stereo parity failed ({name}) sr={sr} cfg={cfg:?}: max_diff={d}"
                );
            }
        }
    }

    // Explicit gain ramps across 50% -> 300% -> 100% -> 50% with presets & DRC on/off
    let mut got_dsp = AudioDsp::new(DEFAULT_SAMPLE_RATE, AudioDspConfig::default());
    let mut exp_dsp = oracle::OracleDsp::new(DEFAULT_SAMPLE_RATE, AudioDspConfig::default());
    let steps: &[(u16, EqPreset)] = &[
        (50, EqPreset::Flat),
        (300, EqPreset::Projector),
        (200, EqPreset::Night),
        (100, EqPreset::Dialogue),
        (150, EqPreset::Cinema),
        (100, EqPreset::Flat),
        (50, EqPreset::Night),
        (300, EqPreset::Flat),
    ];
    for &(boost, preset) in steps {
        let mut cfg = AudioDspConfig { boost_percent: boost, ..Default::default() };
        cfg.apply_preset(preset);
        got_dsp.set_config(cfg);
        exp_dsp.set_config(cfg);
        for chunk_len in [1usize, 7, 256, 1024] {
            let mut g = base_program[..chunk_len].to_vec();
            let mut e = base_program[..chunk_len].to_vec();
            got_dsp.process_stereo_frames(&mut g);
            exp_dsp.process_stereo_frames(&mut e);
            let d = max_diff_stereo(&g, &e);
            assert!(
                d <= 1,
                "ramp parity failed boost={boost} preset={preset:?} len={chunk_len}: max_diff={d}"
            );
        }
    }
}

#[test]
fn parity_interleaved_mono_stereo() {
    let stereo_src: Vec<i16> = make_stereo_program(1024, 0xfeed_face_cafe_babe)
        .into_iter()
        .flatten()
        .collect();
    let mono_src: Vec<i16> = stereo_src.iter().step_by(2).copied().collect();

    for cfg in all_test_configs() {
        let mut gd = AudioDsp::new(DEFAULT_SAMPLE_RATE, cfg);
        let mut ed = oracle::OracleDsp::new(DEFAULT_SAMPLE_RATE, cfg);

        let mut g2 = stereo_src.clone();
        let mut e2 = stereo_src.clone();
        gd.process_interleaved_i16(&mut g2, 2);
        ed.process_interleaved_i16(&mut e2, 2);
        let d2 = max_diff_i16(&g2, &e2);
        assert!(d2 <= 1, "interleaved stereo parity failed cfg={cfg:?}: {d2}");

        let mut g1 = mono_src.clone();
        let mut e1 = mono_src.clone();
        gd.process_interleaved_i16(&mut g1, 1);
        ed.process_interleaved_i16(&mut e1, 1);
        let d1 = max_diff_i16(&g1, &e1);
        assert!(d1 <= 1, "interleaved mono parity failed cfg={cfg:?}: {d1}");
    }
}

#[test]
fn parity_surround_downmix_all_channels() {
    for &ch in &[1usize, 2, 3, 6, 8] {
        for &frames in &[0usize, 1, 3, 7, 16, 1025] {
            let src = make_surround_program(frames, ch, 0x55aa_1234_5678_9001 + ch as u64);
            let full_scale: Vec<i16> = (0..frames * ch)
                .map(|i| if i % 2 == 0 { i16::MAX } else { i16::MIN })
                .collect();

            for &preset in &[
                EqPreset::Flat,
                EqPreset::Projector,
                EqPreset::Night,
                EqPreset::Cinema,
            ] {
                for &boost in &[50u16, 100, 200, 300] {
                    let mut cfg = AudioDspConfig { boost_percent: boost, ..Default::default() };
                    cfg.apply_preset(preset);

                    for (tag, buf) in [("prog", &src[..]), ("full", &full_scale[..])] {
                        let mut gd = AudioDsp::new(DEFAULT_SAMPLE_RATE, cfg);
                        let mut ed = oracle::OracleDsp::new(DEFAULT_SAMPLE_RATE, cfg);
                        let mut g_out = vec![[0i16; 2]; frames];
                        let mut e_out = vec![[0i16; 2]; frames];
                        let gn = gd.downmix_surround_to_stereo(buf, ch, &mut g_out);
                        let en = ed.downmix_surround_to_stereo(buf, ch, &mut e_out);
                        assert_eq!(gn, en);
                        let d = max_diff_stereo(&g_out[..gn], &e_out[..en]);
                        assert!(
                            d <= 1,
                            "downmix parity failed ch={ch} frames={frames} {tag} preset={preset:?} boost={boost}: max_diff={d}"
                        );
                    }
                }
            }
        }
    }
}

fn bench_stats<F: FnMut()>(name: &str, frames: usize, warmup: usize, iters: usize, mut f: F) -> (f64, f64) {
    for _ in 0..warmup {
        f();
    }
    let mut times_ns = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        times_ns.push(t0.elapsed().as_nanos() as f64);
    }
    times_ns.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min = times_ns[0];
    let p50 = times_ns[iters / 2];
    let p99 = times_ns[((iters as f64 * 0.99) as usize).min(iters - 1)];
    let mfps_p50 = (frames as f64) / (p50 * 1e-3);
    let mfps_min = (frames as f64) / (min * 1e-3);
    println!(
        "{name:34} min={min:9.0}ns p50={p50:9.0}ns p99={p99:9.0}ns  (min={mfps_min:7.2} p50={mfps_p50:7.2} Mframes/s)"
    );
    (min, p50)
}

#[test]
fn bench_audio_dsp_vs_oracle() {
    const FRAMES: usize = 4096;
    const WARMUP: usize = 100;
    const ITERS: usize = 1000;

    let stereo_src = make_stereo_program(FRAMES, 0x0bad_f00d_dead_beef);
    let src_51 = make_surround_program(FRAMES, 6, 0x1111_2222_3333_4444);
    let src_71 = make_surround_program(FRAMES, 8, 0x5555_6666_7777_8888);

    let mut cfg_proj = AudioDspConfig { boost_percent: 200, ..Default::default() };
    cfg_proj.apply_preset(EqPreset::Projector);
    let mut cfg_night = AudioDspConfig { boost_percent: 150, ..Default::default() };
    cfg_night.apply_preset(EqPreset::Night);
    let mut cfg_cinema = AudioDspConfig { boost_percent: 200, ..Default::default() };
    cfg_cinema.apply_preset(EqPreset::Cinema);
    let cfg_gain200 = AudioDspConfig { boost_percent: 200, ..Default::default() };
    let cfg_gain80 = AudioDspConfig { boost_percent: 80, ..Default::default() };
    let cfg_drc_only = AudioDspConfig {
        boost_percent: 150,
        dialogue_drc: true,
        ..Default::default()
    };

    let cases: &[(&str, AudioDspConfig)] = &[
        ("stereo_gain_80_flat_nodrc", cfg_gain80),
        ("stereo_gain_200_flat_nodrc", cfg_gain200),
        ("stereo_drc_only_150", cfg_drc_only),
        ("stereo_cinema_3band_nodrc_200", cfg_cinema),
        ("stereo_night_2band_drc_150", cfg_night),
        ("stereo_projector_3band_drc_200", cfg_proj),
    ];

    println!("\n=== AudioDsp micro-bench ({FRAMES} frames/iter, {ITERS} iters) ===");
    for &(label, cfg) in cases {
        let mut oracle_dsp = oracle::OracleDsp::new(DEFAULT_SAMPLE_RATE, cfg);
        let mut fast_dsp = AudioDsp::new(DEFAULT_SAMPLE_RATE, cfg);
        let mut buf = stereo_src.clone();

        let (omin, op50) = bench_stats(&format!("ORACLE {label}"), FRAMES, WARMUP, ITERS, || {
            buf.copy_from_slice(&stereo_src);
            oracle_dsp.process_stereo_frames(black_box(&mut buf));
            black_box(&buf);
        });
        let (fmin, fp50) = bench_stats(&format!("FAST   {label}"), FRAMES, WARMUP, ITERS, || {
            buf.copy_from_slice(&stereo_src);
            fast_dsp.process_stereo_frames(black_box(&mut buf));
            black_box(&buf);
        });
        println!("  -> speedup: min={:.2}x  p50={:.2}x", omin / fmin, op50 / fp50);
    }

    // Ramp bench
    {
        let mut oracle_dsp = oracle::OracleDsp::new(DEFAULT_SAMPLE_RATE, cfg_proj);
        let mut fast_dsp = AudioDsp::new(DEFAULT_SAMPLE_RATE, cfg_proj);
        let mut buf = stereo_src.clone();
        let mut toggle = false;
        let (omin, op50) = bench_stats("ORACLE stereo_ramp_proj_100_300", FRAMES, WARMUP, ITERS, || {
            toggle = !toggle;
            let mut c = cfg_proj;
            c.boost_percent = if toggle { 300 } else { 100 };
            oracle_dsp.set_config(c);
            buf.copy_from_slice(&stereo_src);
            oracle_dsp.process_stereo_frames(black_box(&mut buf));
            black_box(&buf);
        });
        let mut toggle = false;
        let (fmin, fp50) = bench_stats("FAST   stereo_ramp_proj_100_300", FRAMES, WARMUP, ITERS, || {
            toggle = !toggle;
            let mut c = cfg_proj;
            c.boost_percent = if toggle { 300 } else { 100 };
            fast_dsp.set_config(c);
            buf.copy_from_slice(&stereo_src);
            fast_dsp.process_stereo_frames(black_box(&mut buf));
            black_box(&buf);
        });
        println!("  -> speedup: min={:.2}x  p50={:.2}x", omin / fmin, op50 / fp50);
    }

    // 5.1 and 7.1 downmix benches (both Flat identity = pure downmix, and Projector 200% = full chain)
    for (label, ch, src, cfg) in [
        ("downmix_51_flat_100", 6usize, &src_51[..], AudioDspConfig::default()),
        ("downmix_51_projector_200", 6usize, &src_51[..], cfg_proj),
        ("downmix_71_flat_100", 8usize, &src_71[..], AudioDspConfig::default()),
        ("downmix_71_projector_200", 8usize, &src_71[..], cfg_proj),
    ] {
        let mut oracle_dsp = oracle::OracleDsp::new(DEFAULT_SAMPLE_RATE, cfg);
        let mut fast_dsp = AudioDsp::new(DEFAULT_SAMPLE_RATE, cfg);
        let mut out = vec![[0i16; 2]; FRAMES];

        let (omin, op50) = bench_stats(&format!("ORACLE {label}"), FRAMES, WARMUP, ITERS, || {
            let n = oracle_dsp.downmix_surround_to_stereo(black_box(src), ch, black_box(&mut out));
            black_box((n, &out));
        });
        let (fmin, fp50) = bench_stats(&format!("FAST   {label}"), FRAMES, WARMUP, ITERS, || {
            let n = fast_dsp.downmix_surround_to_stereo(black_box(src), ch, black_box(&mut out));
            black_box((n, &out));
        });
        println!("  -> speedup: min={:.2}x  p50={:.2}x", omin / fmin, op50 / fp50);
    }
}
