//! SYMP FX Suite — Zero-Allocation Studio-Grade Stereo Audio Processors (`fx_rack.rs`).
//!
//! Four clean-room, zero-dependency, zero-trademark stereo processors plus a unified rack:
//! 1. `SympHallReverb` ("SYMP Hall"): Early reflections + modulated late hall diffuser tank
//!    with `size`, `decay`, `pre_delay_ms`, `damping`, `low_cut_hz`, `width`, `mix`.
//! 2. `SympSpace16` ("SYMP Space16"): 16-channel orthogonal Fast Walsh-Hadamard FDN reverb
//!    with prime-length modulated delay lines, HF/LF damping, freeze/hold mode, `mix`.
//! 3. `SympGrainDelay` ("SYMP GrainDelay"): Real-time circular stereo delay-line granulator
//!    with up to 16 simultaneous Hann-windowed grains (`delay_ms`, `grain_size_ms`, `density`,
//!    `pitch_semitones`, `reverse_prob`, `spray`, `feedback`, `mix`).
//! 4. `SympConsoleStrip` ("SYMP Console"): Pure-Rust bus/mastering strip (`input_drive`,
//!    `tape_warmth` via ADAA1 hysteresis, `console_glue` soft-knee bus saturation,
//!    `air_band` silky high-shelf presence, `sub_tight` HPF, `output_ceiling`).
//! 5. `SympFxRack`: Chains `ConsoleStrip -> GrainDelay -> Space16 / HallReverb` with
//!    per-stage bypass toggles and strict 0-alloc `process_stereo()`.
//!
//! Hard real-time & numerical invariants:
//! - Zero external dependencies, strict 0 heap allocations in `process_stereo()` / `process_sample()`
//! - Exact sample-rate-invariant time constants (`exp(-1 / (tau * fs))`) across 48 / 96 / 192 kHz
//! - Bit-deterministic (`DetRng`), zero NaNs/Infs, bounded output (`peak <= 1.0`)

use alloc::{boxed::Box, vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use crate::primitives::{Adaa1Tanh, CytomicSvf, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::space::soft_limit;

pub const GRAIN_DELAY_MAX_GRAINS: usize = 16;

const HALL_PRE_BUF: usize = 32_768;
const HALL_PRE_MASK: usize = HALL_PRE_BUF - 1;
const HALL_TANK_BUF: usize = 16_384;
const HALL_TANK_MASK: usize = HALL_TANK_BUF - 1;

const SPACE16_CHANNELS: usize = 16;
const SPACE16_BUF_LEN: usize = 16_384;
const SPACE16_BUF_MASK: usize = SPACE16_BUF_LEN - 1;

const GRAIN_BUF_LEN: usize = 262_144; // 2^18 (> 1.36 s even at 192 kHz)
const GRAIN_BUF_MASK: usize = GRAIN_BUF_LEN - 1;

// Mutually prime base delay lengths at 48 kHz (~21 ms .. ~78 ms)
const SPACE16_PRIMES_48K: [f32; SPACE16_CHANNELS] = [
    1013.0, 1151.0, 1291.0, 1439.0, 1597.0, 1759.0, 1933.0, 2111.0,
    2297.0, 2477.0, 2677.0, 2879.0, 3083.0, 3299.0, 3517.0, 3739.0,
];

// Early reflection tap times (ms) and gains for SYMP Hall
const ER_TAPS_L_MS: [f32; 6] = [4.3, 11.7, 19.1, 27.9, 36.7, 47.3];
const ER_TAPS_R_MS: [f32; 6] = [5.9, 13.1, 21.7, 30.7, 40.1, 51.1];
const ER_GAINS: [f32; 6] = [0.62, -0.52, 0.44, -0.36, 0.28, -0.22];

#[inline]
fn lp_coeff_hz(fc_hz: f32, sr: f32) -> f32 {
    (-TAU * fc_hz.clamp(20.0, sr * 0.45) / sr.max(8000.0))
        .exp()
        .clamp(0.01, 0.9995)
}

#[inline]
fn env_coeff_ms(time_ms: f32, sr: f32) -> f32 {
    let samples = (time_ms.max(0.2) * 0.001 * sr.max(8000.0)).max(1.0);
    1.0 - (-1.0 / samples).exp()
}

/// Exact orthogonal 16x16 Fast Walsh-Hadamard Transform (`H = (1/4) * H_16`, `H^T H = I`).
#[inline]
fn fwht16(v: &mut [f32; 16]) {
    let mut step = 1usize;
    while step < 16 {
        let jump = step << 1;
        let mut i = 0usize;
        while i < 16 {
            let mut j = 0usize;
            while j < step {
                let a = v[i + j];
                let b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
                j += 1;
            }
            i += jump;
        }
        step = jump;
    }
    for x in v.iter_mut() {
        *x *= 0.25;
    }
}

// ============================================================================
// Internal Fixed-Capacity Delay & Allpass Helpers (Pre-allocated in `new()`)
// ============================================================================

#[derive(Clone)]
struct BoxDelay {
    buf: Box<[f32]>,
    mask: usize,
    idx: usize,
}

impl BoxDelay {
    fn new(pow2_len: usize) -> Self {
        debug_assert!(pow2_len.is_power_of_two());
        Self {
            buf: vec![0.0_f32; pow2_len].into_boxed_slice(),
            mask: pow2_len - 1,
            idx: 0,
        }
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
    }

    #[inline]
    fn push(&mut self, x: f32) {
        self.buf[self.idx] = x;
        self.idx = (self.idx + 1) & self.mask;
    }

    #[inline]
    fn read_linear(&self, delay_samples: f32) -> f32 {
        let max_d = (self.mask - 3) as f32;
        let d = delay_samples.clamp(1.0, max_d);
        let fl = d.floor();
        let i0 = self.idx.wrapping_sub(fl as usize) & self.mask;
        let i1 = self.idx.wrapping_sub(fl as usize + 1) & self.mask;
        let frac = d - fl;
        self.buf[i0] + frac * (self.buf[i1] - self.buf[i0])
    }
}

#[derive(Clone)]
struct BoxAllpass {
    buf: Box<[f32]>,
    mask: usize,
    idx: usize,
    delay: usize,
}

impl BoxAllpass {
    fn new(pow2_len: usize, delay: usize) -> Self {
        debug_assert!(pow2_len.is_power_of_two());
        let mask = pow2_len - 1;
        Self {
            buf: vec![0.0_f32; pow2_len].into_boxed_slice(),
            mask,
            idx: 0,
            delay: delay.clamp(4, mask - 4),
        }
    }

    fn set_delay(&mut self, delay: usize) {
        self.delay = delay.clamp(4, self.mask - 4);
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
    }

    #[inline]
    fn process(&mut self, x: f32, gain: f32) -> f32 {
        let r = self.idx.wrapping_sub(self.delay) & self.mask;
        let d = self.buf[r];
        let v = x + gain * d;
        self.buf[self.idx] = v;
        self.idx = (self.idx + 1) & self.mask;
        d - gain * v
    }
}

// ============================================================================
// 1. SYMP Hall (`SympHallReverb`)
// ============================================================================

/// Studio Hall Reverb with early reflections + modulated late diffuser tank.
#[derive(Clone)]
pub struct SympHallReverb {
    sample_rate: f32,
    pub size: f32,
    pub decay: f32,
    pub pre_delay_ms: f32,
    pub damping: f32,
    pub low_cut_hz: f32,
    pub width: f32,
    pub mix: f32,

    pre_l: BoxDelay,
    pre_r: BoxDelay,
    er_l: BoxDelay,
    er_r: BoxDelay,
    in_ap: [BoxAllpass; 4],
    tank_ap_l: BoxAllpass,
    tank_ap_r: BoxAllpass,
    tank_d_l: BoxDelay,
    tank_d_r: BoxDelay,

    lp_l: f32,
    lp_r: f32,
    hp_l: f32,
    hp_r: f32,
    lfo_phase: f32,
    denormal_flip: f32,
    sm_mix: Smoother,
}

impl SympHallReverb {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut h = Self {
            sample_rate: sr,
            size: 0.62,
            decay: 0.72,
            pre_delay_ms: 18.0,
            damping: 0.35,
            low_cut_hz: 85.0,
            width: 0.85,
            mix: 0.30,
            pre_l: BoxDelay::new(HALL_PRE_BUF),
            pre_r: BoxDelay::new(HALL_PRE_BUF),
            er_l: BoxDelay::new(HALL_TANK_BUF),
            er_r: BoxDelay::new(HALL_TANK_BUF),
            in_ap: [
                BoxAllpass::new(HALL_TANK_BUF, 223),
                BoxAllpass::new(HALL_TANK_BUF, 317),
                BoxAllpass::new(HALL_TANK_BUF, 541),
                BoxAllpass::new(HALL_TANK_BUF, 709),
            ],
            tank_ap_l: BoxAllpass::new(HALL_TANK_BUF, 1103),
            tank_ap_r: BoxAllpass::new(HALL_TANK_BUF, 1381),
            tank_d_l: BoxDelay::new(HALL_TANK_BUF),
            tank_d_r: BoxDelay::new(HALL_TANK_BUF),
            lp_l: 0.0,
            lp_r: 0.0,
            hp_l: 0.0,
            hp_r: 0.0,
            lfo_phase: 0.0,
            denormal_flip: 1e-20,
            sm_mix: Smoother::new(0.30, 8.0, sr),
        };
        h.set_sample_rate(sr);
        h
    }

    pub fn display_name(&self) -> &'static str {
        "SYMP Hall"
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(8000.0);
        self.sample_rate = sr;
        let s = sr / 48_000.0;
        self.in_ap[0].set_delay((223.0 * s) as usize);
        self.in_ap[1].set_delay((317.0 * s) as usize);
        self.in_ap[2].set_delay((541.0 * s) as usize);
        self.in_ap[3].set_delay((709.0 * s) as usize);
        self.tank_ap_l.set_delay((1103.0 * s) as usize);
        self.tank_ap_r.set_delay((1381.0 * s) as usize);
        self.sm_mix.set_time_ms(8.0, sr);
    }

    pub fn reset(&mut self) {
        self.pre_l.clear();
        self.pre_r.clear();
        self.er_l.clear();
        self.er_r.clear();
        for ap in &mut self.in_ap {
            ap.clear();
        }
        self.tank_ap_l.clear();
        self.tank_ap_r.clear();
        self.tank_d_l.clear();
        self.tank_d_r.clear();
        self.lp_l = 0.0;
        self.lp_r = 0.0;
        self.hp_l = 0.0;
        self.hp_r = 0.0;
        self.lfo_phase = 0.0;
        self.sm_mix.reset(self.mix.clamp(0.0, 1.0));
    }

    #[inline]
    pub fn process_sample(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let sr = self.sample_rate;
        let s = sr / 48_000.0;
        self.denormal_flip = -self.denormal_flip;
        self.sm_mix.set_target(self.mix.clamp(0.0, 1.0));
        let mix = self.sm_mix.next();

        // Pre-delay
        let pre_samps = (self.pre_delay_ms.clamp(0.0, 120.0) * 0.001 * sr)
            .clamp(1.0, (HALL_PRE_MASK - 4) as f32);
        self.pre_l.push(in_l + self.denormal_flip);
        self.pre_r.push(in_r - self.denormal_flip);
        let pd_l = self.pre_l.read_linear(pre_samps);
        let pd_r = self.pre_r.read_linear(pre_samps);

        // Early reflections (6 stereo prime-spaced taps)
        let size = self.size.clamp(0.0, 1.0);
        let size_scale = 0.55 + 0.65 * size;
        self.er_l.push(pd_l);
        self.er_r.push(pd_r);
        let mut early_l = 0.0_f32;
        let mut early_r = 0.0_f32;
        for t in 0..6 {
            let dl = ER_TAPS_L_MS[t] * size_scale * 0.001 * sr;
            let dr = ER_TAPS_R_MS[t] * size_scale * 0.001 * sr;
            early_l += ER_GAINS[t] * self.er_l.read_linear(dl);
            early_r += ER_GAINS[t] * self.er_r.read_linear(dr);
        }
        early_l *= 0.36;
        early_r *= 0.36;

        // 4-stage input diffuser into late hall tank
        let mono_in = 0.5 * (pd_l + pd_r) + 0.25 * (early_l + early_r);
        let mut diff = self.in_ap[0].process(mono_in, 0.70);
        diff = self.in_ap[1].process(diff, 0.68);
        diff = self.in_ap[2].process(diff, 0.62);
        diff = self.in_ap[3].process(diff, 0.60);

        // Slow modulation dissolves metallic room modes
        self.lfo_phase += 0.47 / sr;
        if self.lfo_phase >= 1.0 {
            self.lfo_phase -= 1.0;
        }
        let mod_samps = 0.22 * (self.lfo_phase * TAU).sin() * 0.001 * sr;

        let tank_len_l = (3947.0 * s * size_scale).clamp(64.0, (HALL_TANK_MASK - 32) as f32);
        let tank_len_r = (4327.0 * s * size_scale).clamp(64.0, (HALL_TANK_MASK - 32) as f32);

        let fb = 0.38 + 0.55 * self.decay.clamp(0.0, 1.0);
        let damp_fc = 15_000.0 * (1200.0 / 15_000.0_f32).powf(self.damping.clamp(0.0, 1.0));
        let lp_a = lp_coeff_hz(damp_fc, sr);
        let hp_a = lp_coeff_hz(self.low_cut_hz.clamp(20.0, 800.0), sr);

        let fb_l = self.tank_d_r.read_linear(tank_len_r - mod_samps);
        let fb_r = self.tank_d_l.read_linear(tank_len_l + mod_samps);

        // HF damping (1-pole LP)
        self.lp_l = (1.0 - lp_a) * fb_l + lp_a * self.lp_l;
        self.lp_r = (1.0 - lp_a) * fb_r + lp_a * self.lp_r;

        // Low-cut (1-pole HP)
        self.hp_l = (1.0 - hp_a) * self.lp_l + hp_a * self.hp_l;
        self.hp_r = (1.0 - hp_a) * self.lp_r + hp_a * self.hp_r;
        let filt_l = self.lp_l - self.hp_l;
        let filt_r = self.lp_r - self.hp_r;

        let tl = self.tank_ap_l.process(diff + fb * filt_l, 0.54);
        let tr = self.tank_ap_r.process(diff + fb * filt_r, 0.54);
        self.tank_d_l.push(tl);
        self.tank_d_r.push(tr);

        let late_l = 0.52 * self.tank_d_l.read_linear(tank_len_l * 0.33)
            + 0.48 * self.tank_d_r.read_linear(tank_len_r * 0.71);
        let late_r = 0.52 * self.tank_d_r.read_linear(tank_len_r * 0.29)
            + 0.48 * self.tank_d_l.read_linear(tank_len_l * 0.67);

        let raw_wet_l = 0.35 * early_l + 0.75 * late_l;
        let raw_wet_r = 0.35 * early_r + 0.75 * late_r;

        // Stereo width via Mid/Side
        let mid = 0.5 * (raw_wet_l + raw_wet_r);
        let side = 0.5 * (raw_wet_l - raw_wet_r) * self.width.clamp(0.0, 1.0);
        let wet_l = mid + side;
        let wet_r = mid - side;

        let out_l = in_l * (1.0 - mix) + wet_l * mix;
        let out_r = in_r * (1.0 - mix) + wet_r * mix;
        (soft_limit(out_l), soft_limit(out_r))
    }

    pub fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        let n = l.len().min(r.len());
        for i in 0..n {
            let (ol, or) = self.process_sample(l[i], r[i]);
            l[i] = ol;
            r[i] = or;
        }
    }
}

// ============================================================================
// 2. SYMP Space16 (`SympSpace16`) — 16-Channel Hadamard FDN Reverb
// ============================================================================

/// 16-channel orthogonal Fast Walsh-Hadamard FDN reverb with modulation & freeze mode.
#[derive(Clone)]
pub struct SympSpace16 {
    sample_rate: f32,
    pub size: f32,
    pub decay: f32,
    pub hf_damp: f32,
    pub lf_damp: f32,
    pub mod_depth: f32,
    pub freeze: bool,
    pub mix: f32,

    buf: Box<[f32]>, // SPACE16_CHANNELS * SPACE16_BUF_LEN
    write_idx: [usize; SPACE16_CHANNELS],
    lp: [f32; SPACE16_CHANNELS],
    hp: [f32; SPACE16_CHANNELS],
    lfo_phases: [f32; SPACE16_CHANNELS],
    denormal_flip: f32,
    sm_mix: Smoother,
}

impl SympSpace16 {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut lfo_phases = [0.0_f32; SPACE16_CHANNELS];
        for i in 0..SPACE16_CHANNELS {
            lfo_phases[i] = i as f32 / SPACE16_CHANNELS as f32;
        }
        Self {
            sample_rate: sr,
            size: 0.65,
            decay: 0.78,
            hf_damp: 0.35,
            lf_damp: 0.15,
            mod_depth: 0.40,
            freeze: false,
            mix: 0.35,
            buf: vec![0.0_f32; SPACE16_CHANNELS * SPACE16_BUF_LEN].into_boxed_slice(),
            write_idx: [0; SPACE16_CHANNELS],
            lp: [0.0; SPACE16_CHANNELS],
            hp: [0.0; SPACE16_CHANNELS],
            lfo_phases,
            denormal_flip: 1e-20,
            sm_mix: Smoother::new(0.35, 8.0, sr),
        }
    }

    pub fn display_name(&self) -> &'static str {
        "SYMP Space16"
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(8000.0);
        self.sample_rate = sr;
        self.sm_mix.set_time_ms(8.0, sr);
    }

    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write_idx = [0; SPACE16_CHANNELS];
        self.lp = [0.0; SPACE16_CHANNELS];
        self.hp = [0.0; SPACE16_CHANNELS];
        for i in 0..SPACE16_CHANNELS {
            self.lfo_phases[i] = i as f32 / SPACE16_CHANNELS as f32;
        }
        self.sm_mix.reset(self.mix.clamp(0.0, 1.0));
    }

    #[inline]
    pub fn process_sample(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let sr = self.sample_rate;
        let s = sr / 48_000.0;
        self.denormal_flip = -self.denormal_flip;
        self.sm_mix.set_target(self.mix.clamp(0.0, 1.0));
        let mix = self.sm_mix.next();

        let size_scale = 0.50 + 0.55 * self.size.clamp(0.0, 1.0);
        let mod_amp_samps = 0.25 * self.mod_depth.clamp(0.0, 1.0) * 0.001 * sr;

        let hf_fc = 16_000.0 * (1000.0 / 16_000.0_f32).powf(self.hf_damp.clamp(0.0, 1.0));
        let lp_a = lp_coeff_hz(hf_fc, sr);
        let lf_fc = 20.0 + 380.0 * self.lf_damp.clamp(0.0, 1.0);
        let hp_a = lp_coeff_hz(lf_fc, sr);

        let feedback = if self.freeze {
            0.9998
        } else {
            0.40 + 0.56 * self.decay.clamp(0.0, 1.0)
        };

        let mut taps = [0.0_f32; SPACE16_CHANNELS];

        for ch in 0..SPACE16_CHANNELS {
            // Independent slow modulation rates across the 16 lines
            let rate = 0.27 + (ch as f32) * 0.029;
            self.lfo_phases[ch] += rate / sr;
            if self.lfo_phases[ch] >= 1.0 {
                self.lfo_phases[ch] -= 1.0;
            }
            let mod_off = (self.lfo_phases[ch] * TAU).sin() * mod_amp_samps;
            let delay = (SPACE16_PRIMES_48K[ch] * s * size_scale + mod_off)
                .clamp(16.0, (SPACE16_BUF_LEN - 8) as f32);

            let fl = delay.floor();
            let base = ch * SPACE16_BUF_LEN;
            let w = self.write_idx[ch];
            let i0 = w.wrapping_sub(fl as usize) & SPACE16_BUF_MASK;
            let i1 = w.wrapping_sub(fl as usize + 1) & SPACE16_BUF_MASK;
            let frac = delay - fl;
            let raw = self.buf[base + i0] + frac * (self.buf[base + i1] - self.buf[base + i0]);

            if self.freeze {
                // In freeze mode, keep spectrum intact with gentle safety bounding
                taps[ch] = raw.clamp(-1.5, 1.5);
            } else {
                // HF damping (1-pole LP)
                self.lp[ch] = (1.0 - lp_a) * raw + lp_a * self.lp[ch];
                // LF damping (gentle HP subtraction)
                self.hp[ch] = (1.0 - hp_a) * self.lp[ch] + hp_a * self.hp[ch];
                let lf_att = self.lf_damp.clamp(0.0, 1.0) * 0.65;
                taps[ch] = self.lp[ch] - lf_att * self.hp[ch];
            }
        }

        // Orthogonal 16x16 Fast Walsh-Hadamard feedback mixing
        let mut mixed = taps;
        fwht16(&mut mixed);

        let inj_l = if self.freeze { 0.0 } else { (in_l + self.denormal_flip) * 0.25 };
        let inj_r = if self.freeze { 0.0 } else { (in_r - self.denormal_flip) * 0.25 };

        for ch in 0..SPACE16_CHANNELS {
            let base = ch * SPACE16_BUF_LEN;
            let w = self.write_idx[ch];
            let sign = if (ch & 2) == 0 { 1.0 } else { -1.0 };
            let inj = if (ch & 1) == 0 { inj_l * sign } else { inj_r * sign };
            let next_val = mixed[ch] * feedback + inj;
            self.buf[base + w] = if self.freeze {
                // Prevent runaway while holding infinite tail
                1.2 * (next_val * (1.0 / 1.2)).tanh()
            } else {
                next_val
            };
            self.write_idx[ch] = (w + 1) & SPACE16_BUF_MASK;
        }

        // Decorrelated stereo output taps across even/odd channels
        let mut wet_l = 0.0_f32;
        let mut wet_r = 0.0_f32;
        for ch in 0..SPACE16_CHANNELS {
            let sign = if (ch & 4) == 0 { 1.0 } else { -1.0 };
            if (ch & 1) == 0 {
                wet_l += taps[ch] * sign;
            } else {
                wet_r += taps[ch] * sign;
            }
        }
        wet_l *= 0.35;
        wet_r *= 0.35;

        let out_l = in_l * (1.0 - mix) + wet_l * mix;
        let out_r = in_r * (1.0 - mix) + wet_r * mix;
        (soft_limit(out_l), soft_limit(out_r))
    }

    pub fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        let n = l.len().min(r.len());
        for i in 0..n {
            let (ol, or) = self.process_sample(l[i], r[i]);
            l[i] = ol;
            r[i] = or;
        }
    }
}

// ============================================================================
// 3. SYMP GrainDelay (`SympGrainDelay`) — Circular Stereo Granulator
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct DelayGrain {
    active: bool,
    read_pos: f32,
    step: f32,
    age: f32,
    duration: f32,
    pan_l: f32,
    pan_r: f32,
}

impl DelayGrain {
    const fn new() -> Self {
        Self {
            active: false,
            read_pos: 0.0,
            step: 1.0,
            age: 0.0,
            duration: 1024.0,
            pan_l: 0.7071,
            pan_r: 0.7071,
        }
    }
}

/// Real-time circular delay-line granulator with up to 16 simultaneous Hann-windowed grains.
#[derive(Clone)]
pub struct SympGrainDelay {
    sample_rate: f32,
    pub delay_ms: f32,
    pub grain_size_ms: f32,
    pub density: f32,
    pub pitch_semitones: f32,
    pub reverse_prob: f32,
    pub spray: f32,
    pub feedback: f32,
    pub mix: f32,

    buf_l: Box<[f32]>,
    buf_r: Box<[f32]>,
    write_idx: usize,
    grains: [DelayGrain; GRAIN_DELAY_MAX_GRAINS],
    spawn_accum: f32,
    rng: DetRng,
    fb_l: f32,
    fb_r: f32,
    fb_shaper_l: Adaa1Tanh,
    fb_shaper_r: Adaa1Tanh,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    sm_mix: Smoother,
}

impl SympGrainDelay {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        Self {
            sample_rate: sr,
            delay_ms: 240.0,
            grain_size_ms: 85.0,
            density: 14.0,
            pitch_semitones: 0.0,
            reverse_prob: 0.20,
            spray: 0.25,
            feedback: 0.35,
            mix: 0.35,
            buf_l: vec![0.0_f32; GRAIN_BUF_LEN].into_boxed_slice(),
            buf_r: vec![0.0_f32; GRAIN_BUF_LEN].into_boxed_slice(),
            write_idx: 0,
            grains: [DelayGrain::new(); GRAIN_DELAY_MAX_GRAINS],
            spawn_accum: 1.0,
            rng: DetRng::new(0x6772_6169_6E5F_0016),
            fb_l: 0.0,
            fb_r: 0.0,
            fb_shaper_l: Adaa1Tanh::new(),
            fb_shaper_r: Adaa1Tanh::new(),
            dc_l: SrDcBlocker::new(sr, 20.0),
            dc_r: SrDcBlocker::new(sr, 20.0),
            sm_mix: Smoother::new(0.35, 8.0, sr),
        }
    }

    pub fn display_name(&self) -> &'static str {
        "SYMP GrainDelay"
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(8000.0);
        self.sample_rate = sr;
        self.dc_l.set_sample_rate(sr, 20.0);
        self.dc_r.set_sample_rate(sr, 20.0);
        self.sm_mix.set_time_ms(8.0, sr);
    }

    pub fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.grains = [DelayGrain::new(); GRAIN_DELAY_MAX_GRAINS];
        self.spawn_accum = 1.0;
        self.rng = DetRng::new(0x6772_6169_6E5F_0016);
        self.fb_l = 0.0;
        self.fb_r = 0.0;
        self.fb_shaper_l.clear();
        self.fb_shaper_r.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.sm_mix.reset(self.mix.clamp(0.0, 1.0));
    }

    #[inline]
    fn read_buf(buf: &[f32], pos: f32) -> f32 {
        let wrapped = pos.rem_euclid(GRAIN_BUF_LEN as f32);
        let i0 = (wrapped as usize) & GRAIN_BUF_MASK;
        let i1 = (i0 + 1) & GRAIN_BUF_MASK;
        let frac = wrapped - wrapped.floor();
        buf[i0] + frac * (buf[i1] - buf[i0])
    }

    fn spawn_grain(&mut self) {
        let sr = self.sample_rate;
        let mut slot = 0usize;
        let mut found_free = false;
        let mut max_age = -1.0_f32;
        for i in 0..GRAIN_DELAY_MAX_GRAINS {
            if !self.grains[i].active {
                slot = i;
                found_free = true;
                break;
            }
            if self.grains[i].age > max_age {
                max_age = self.grains[i].age;
                slot = i;
            }
        }
        let _ = found_free;

        let dur_samps = (self.grain_size_ms.clamp(10.0, 300.0) * 0.001 * sr)
            .clamp(64.0, (GRAIN_BUF_LEN / 4) as f32);
        let rate = 2.0_f32.powf(self.pitch_semitones.clamp(-24.0, 24.0) / 12.0);
        let u_rev = self.rng.next_bipolar() * 0.5 + 0.5;
        let reverse = u_rev < self.reverse_prob.clamp(0.0, 1.0);
        let step = if reverse { -rate } else { rate };

        // Ensure forward pitch-up grains never overtake the write head
        let min_safe_delay = if !reverse && rate > 1.0 {
            (rate - 1.0) * dur_samps + 32.0
        } else {
            32.0
        };
        let spray_amt = self.spray.clamp(0.0, 1.0);
        let spray_samps = self.rng.next_bipolar() * spray_amt * 0.12 * sr;
        let base_delay = self.delay_ms.clamp(10.0, 1000.0) * 0.001 * sr;
        let max_delay = (GRAIN_BUF_LEN - 64) as f32 - dur_samps * rate;
        let delay = (base_delay + spray_samps).clamp(min_safe_delay, max_delay.max(min_safe_delay));

        let start_pos = (self.write_idx as f32 - delay).rem_euclid(GRAIN_BUF_LEN as f32);
        let pan = (self.rng.next_bipolar() * spray_amt * 0.75).clamp(-1.0, 1.0);
        let angle = (pan + 1.0) * 0.25 * PI;

        self.grains[slot] = DelayGrain {
            active: true,
            read_pos: start_pos,
            step,
            age: 0.0,
            duration: dur_samps,
            pan_l: angle.cos(),
            pan_r: angle.sin(),
        };
    }

    #[inline]
    pub fn process_sample(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let sr = self.sample_rate;
        self.sm_mix.set_target(self.mix.clamp(0.0, 1.0));
        let mix = self.sm_mix.next();

        // Write input + bounded saturated feedback into circular stereo buffer
        let fb = self.feedback.clamp(0.0, 0.88);
        self.buf_l[self.write_idx] = in_l + fb * self.fb_l;
        self.buf_r[self.write_idx] = in_r + fb * self.fb_r;

        // Deterministic grain scheduler
        let density = self.density.clamp(1.0, 40.0);
        self.spawn_accum += density / sr;
        if self.spawn_accum >= 1.0 {
            self.spawn_accum -= 1.0;
            self.spawn_grain();
        }

        // Sum all active Hann-windowed grains
        let mut wet_l = 0.0_f32;
        let mut wet_r = 0.0_f32;
        let mut active_weight = 0.0_f32;

        for i in 0..GRAIN_DELAY_MAX_GRAINS {
            let g = &mut self.grains[i];
            if !g.active {
                continue;
            }
            let u = (g.age / g.duration).clamp(0.0, 1.0);
            let win = 0.5 * (1.0 - (TAU * u).cos());
            let sl = Self::read_buf(&self.buf_l, g.read_pos) * win;
            let sr_val = Self::read_buf(&self.buf_r, g.read_pos) * win;

            wet_l += sl * g.pan_l;
            wet_r += sr_val * g.pan_r;
            active_weight += win;

            g.read_pos = (g.read_pos + g.step).rem_euclid(GRAIN_BUF_LEN as f32);
            g.age += 1.0;
            if g.age >= g.duration {
                g.active = false;
            }
        }

        // Smooth overlap normalization keeps energy consistent across density changes
        let norm = 1.0 / (1.0 + 0.45 * active_weight).sqrt();
        let norm_l = wet_l * norm;
        let norm_r = wet_r * norm;

        // DC-blocked, ADAA1-saturated feedback state guarantees stability at max feedback
        self.fb_l = self.fb_shaper_l.process(self.dc_l.process(norm_l) * 1.1) * 0.9;
        self.fb_r = self.fb_shaper_r.process(self.dc_r.process(norm_r) * 1.1) * 0.9;

        self.write_idx = (self.write_idx + 1) & GRAIN_BUF_MASK;

        let out_l = in_l * (1.0 - mix) + norm_l * mix;
        let out_r = in_r * (1.0 - mix) + norm_r * mix;
        (soft_limit(out_l), soft_limit(out_r))
    }

    pub fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        let n = l.len().min(r.len());
        for i in 0..n {
            let (ol, or) = self.process_sample(l[i], r[i]);
            l[i] = ol;
            r[i] = or;
        }
    }
}

// ============================================================================
// 4. SYMP Console (`SympConsoleStrip`) — Pure-Rust Bus / Mastering Strip
// ============================================================================

/// Studio bus / mastering strip with sub-tight HPF, ADAA1 tape hysteresis,
/// soft-knee console glue, silky air band, and smooth output ceiling.
#[derive(Clone)]
pub struct SympConsoleStrip {
    sample_rate: f32,
    pub input_drive: f32,
    pub tape_warmth: f32,
    pub console_glue: f32,
    pub air_band: f32,
    pub sub_tight: f32,
    pub output_ceiling: f32,

    hpf_l: CytomicSvf,
    hpf_r: CytomicSvf,
    air_l: CytomicSvf,
    air_r: CytomicSvf,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,

    tape_adaa_l: Adaa1Tanh,
    tape_adaa_r: Adaa1Tanh,
    tape_hyst_l: f32,
    tape_hyst_r: f32,

    glue_env: f32,
    glue_adaa_l: Adaa1Tanh,
    glue_adaa_r: Adaa1Tanh,
}

impl SympConsoleStrip {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        Self {
            sample_rate: sr,
            input_drive: 0.25,
            tape_warmth: 0.35,
            console_glue: 0.30,
            air_band: 0.25,
            sub_tight: 32.0,
            output_ceiling: 0.96,
            hpf_l: CytomicSvf::new(),
            hpf_r: CytomicSvf::new(),
            air_l: CytomicSvf::new(),
            air_r: CytomicSvf::new(),
            dc_l: SrDcBlocker::new(sr, 12.0),
            dc_r: SrDcBlocker::new(sr, 12.0),
            tape_adaa_l: Adaa1Tanh::new(),
            tape_adaa_r: Adaa1Tanh::new(),
            tape_hyst_l: 0.0,
            tape_hyst_r: 0.0,
            glue_env: 0.0,
            glue_adaa_l: Adaa1Tanh::new(),
            glue_adaa_r: Adaa1Tanh::new(),
        }
    }

    pub fn display_name(&self) -> &'static str {
        "SYMP Console"
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(8000.0);
        self.sample_rate = sr;
        self.dc_l.set_sample_rate(sr, 12.0);
        self.dc_r.set_sample_rate(sr, 12.0);
    }

    pub fn reset(&mut self) {
        self.hpf_l.clear();
        self.hpf_r.clear();
        self.air_l.clear();
        self.air_r.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.tape_adaa_l.clear();
        self.tape_adaa_r.clear();
        self.tape_hyst_l = 0.0;
        self.tape_hyst_r = 0.0;
        self.glue_env = 0.0;
        self.glue_adaa_l.clear();
        self.glue_adaa_r.clear();
    }

    #[inline]
    pub fn process_sample(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let sr = self.sample_rate;

        // 1. Sub-tight 2-pole Butterworth HPF + DC blocker
        let sub_fc = self.sub_tight.clamp(20.0, 120.0);
        let mut xl = self.dc_l.process(self.hpf_l.process(in_l, sub_fc, 0.7071, SvfMode::Hp12, sr));
        let mut xr = self.dc_r.process(self.hpf_r.process(in_r, sub_fc, 0.7071, SvfMode::Hp12, sr));

        // 2. Console preamp input drive
        let drive = self.input_drive.clamp(0.0, 1.0);
        let in_gain = 1.0 + 2.5 * drive;
        xl *= in_gain;
        xr *= in_gain;

        // 3. Tape warmth via ADAA1 hysteresis (magnetic lag state + subtle HF slew)
        let tape = self.tape_warmth.clamp(0.0, 1.0);
        if tape > 1e-4 {
            let hyst_a = lp_coeff_hz(6500.0 - 2500.0 * tape, sr);
            self.tape_hyst_l = (1.0 - hyst_a) * xl + hyst_a * self.tape_hyst_l;
            self.tape_hyst_r = (1.0 - hyst_a) * xr + hyst_a * self.tape_hyst_r;
            let tape_drive = 1.0 + 2.4 * tape;
            let sat_l = self.tape_adaa_l.process((xl + 0.18 * tape * self.tape_hyst_l) * tape_drive)
                / (1.0 + 0.55 * tape);
            let sat_r = self.tape_adaa_r.process((xr + 0.18 * tape * self.tape_hyst_r) * tape_drive)
                / (1.0 + 0.55 * tape);
            xl = xl * (1.0 - tape) + sat_l * tape;
            xr = xr * (1.0 - tape) + sat_r * tape;
        }

        // 4. Console glue: soft-knee linked stereo RMS bus compression + subtle bus saturation
        let glue = self.console_glue.clamp(0.0, 1.0);
        let det = (0.5 * (xl * xl + xr * xr)).sqrt();
        let coeff = if det > self.glue_env {
            env_coeff_ms(10.0, sr)
        } else {
            env_coeff_ms(120.0, sr)
        };
        self.glue_env += coeff * (det - self.glue_env);

        let thresh = 0.55 - 0.30 * glue;
        let over = (self.glue_env - thresh).max(0.0);
        let gr = 1.0 / (1.0 + glue * 2.2 * over);
        let makeup = 1.0 + 0.25 * glue;
        xl = self.glue_adaa_l.process(xl * gr * makeup * (1.0 + 0.45 * glue)) / (1.0 + 0.22 * glue);
        xr = self.glue_adaa_r.process(xr * gr * makeup * (1.0 + 0.45 * glue)) / (1.0 + 0.22 * glue);

        // 5. Silky high-shelf Air Band (> 9.5 kHz presence)
        let air = self.air_band.clamp(0.0, 1.0);
        if air > 1e-4 {
            let hi_l = self.air_l.process(xl, 9500.0, 0.65, SvfMode::Hp12, sr);
            let hi_r = self.air_r.process(xr, 9500.0, 0.65, SvfMode::Hp12, sr);
            xl += hi_l * (0.55 * air);
            xr += hi_r * (0.55 * air);
        }

        // Compensate preamp gain lightly so unity stays musical
        let norm_comp = 1.0 / (1.0 + 0.45 * drive);
        xl *= norm_comp;
        xr *= norm_comp;

        // 6. Smooth output ceiling limiter (strictly bounded <= output_ceiling <= 1.0)
        let ceil = self.output_ceiling.clamp(0.1, 1.0);
        let ol = soft_limit(xl / ceil) * ceil;
        let or = soft_limit(xr / ceil) * ceil;
        (ol, or)
    }

    pub fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        let n = l.len().min(r.len());
        for i in 0..n {
            let (ol, or) = self.process_sample(l[i], r[i]);
            l[i] = ol;
            r[i] = or;
        }
    }
}

// ============================================================================
// 5. Unified SYMP FX Rack (`SympFxRack`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FxReverbMode {
    Hall,
    Space16,
    Both,
}

/// Combined studio FX chain: `ConsoleStrip -> GrainDelay -> Space16 / HallReverb`
/// with per-stage bypass toggles and strict zero-allocation `process_stereo()`.
#[derive(Clone)]
pub struct SympFxRack {
    pub console: SympConsoleStrip,
    pub grain_delay: SympGrainDelay,
    pub hall: SympHallReverb,
    pub space16: SympSpace16,

    pub console_bypass: bool,
    pub grain_bypass: bool,
    pub reverb_bypass: bool,
    pub reverb_mode: FxReverbMode,
}

impl SympFxRack {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        Self {
            console: SympConsoleStrip::new(sr),
            grain_delay: SympGrainDelay::new(sr),
            hall: SympHallReverb::new(sr),
            space16: SympSpace16::new(sr),
            console_bypass: false,
            grain_bypass: false,
            reverb_bypass: false,
            reverb_mode: FxReverbMode::Hall,
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = sample_rate.max(8000.0);
        self.console.set_sample_rate(sr);
        self.grain_delay.set_sample_rate(sr);
        self.hall.set_sample_rate(sr);
        self.space16.set_sample_rate(sr);
    }

    pub fn reset(&mut self) {
        self.console.reset();
        self.grain_delay.reset();
        self.hall.reset();
        self.space16.reset();
    }

    pub fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        if !self.console_bypass {
            self.console.process_stereo(l, r);
        }
        if !self.grain_bypass {
            self.grain_delay.process_stereo(l, r);
        }
        if !self.reverb_bypass {
            match self.reverb_mode {
                FxReverbMode::Hall => self.hall.process_stereo(l, r),
                FxReverbMode::Space16 => self.space16.process_stereo(l, r),
                FxReverbMode::Both => {
                    self.space16.process_stereo(l, r);
                    self.hall.process_stereo(l, r);
                }
            }
        }
        let n = l.len().min(r.len());
        for i in 0..n {
            l[i] = soft_limit(l[i]);
            r[i] = soft_limit(r[i]);
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hall_reverb_impulse_response_and_tail_decay() {
        let mut hall = SympHallReverb::new(48_000.0);
        hall.mix = 1.0;
        hall.decay = 0.75;
        hall.pre_delay_ms = 10.0;
        hall.reset();

        let mut early_energy = 0.0_f32;
        let mut mid_energy = 0.0_f32;
        let mut late_energy = 0.0_f32;
        let mut peak = 0.0_f32;

        // Render 4 seconds of impulse response
        let total = 48_000 * 4;
        for i in 0..total {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let (l, r) = hall.process_sample(x, x);
            assert!(l.is_finite() && r.is_finite());
            peak = peak.max(l.abs()).max(r.abs());
            let e = l * l + r * r;
            if i < 48_000 {
                early_energy += e;
            } else if i < 48_000 * 2 {
                mid_energy += e;
            } else if i >= 48_000 * 3 {
                late_energy += e;
            }
        }
        assert!(peak <= 1.0, "Hall peak exceeded 1.0: {peak}");
        assert!(early_energy > 1e-3, "Hall impulse too quiet: {early_energy}");
        assert!(mid_energy > 1e-6, "Hall tail decayed too quickly: {mid_energy}");
        assert!(
            late_energy < early_energy * 0.25,
            "Hall tail did not decay: early={early_energy}, late={late_energy}"
        );
    }

    #[test]
    fn space16_hadamard_tail_decay_and_freeze_hold() {
        // 1) Normal impulse tail decay
        let mut sp = SympSpace16::new(48_000.0);
        sp.mix = 1.0;
        sp.decay = 0.72;
        sp.freeze = false;
        sp.reset();

        let mut e_first = 0.0_f32;
        let mut e_last = 0.0_f32;
        for i in 0..(48_000 * 3) {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let (l, r) = sp.process_sample(x, x);
            assert!(l.is_finite() && r.is_finite());
            assert!(l.abs() <= 1.0 && r.abs() <= 1.0);
            let e = l * l + r * r;
            if i < 48_000 {
                e_first += e;
            } else if i >= 48_000 * 2 {
                e_last += e;
            }
        }
        assert!(e_first > 1e-3, "Space16 impulse too quiet: {e_first}");
        assert!(e_last < e_first * 0.3, "Space16 did not decay: first={e_first}, last={e_last}");

        // 2) Freeze mode sustains energy without exploding
        sp.reset();
        sp.mix = 1.0;
        for i in 0..4800 {
            let x = (i as f32 * 0.05).sin() * 0.5;
            let _ = sp.process_sample(x, x);
        }
        sp.freeze = true;
        let mut e_freeze_late = 0.0_f32;
        for i in 0..48_000 {
            let (l, r) = sp.process_sample(0.0, 0.0);
            assert!(l.is_finite() && r.is_finite());
            assert!(l.abs() <= 1.0 && r.abs() <= 1.0);
            if i >= 36_000 {
                e_freeze_late += l * l + r * r;
            }
        }
        assert!(e_freeze_late > 1.0, "Space16 freeze failed to sustain tail: {e_freeze_late}");
    }

    #[test]
    fn grain_delay_pitch_reverse_and_max_feedback_stability() {
        let mut gd = SympGrainDelay::new(48_000.0);
        gd.delay_ms = 120.0;
        gd.grain_size_ms = 65.0;
        gd.density = 24.0;
        gd.pitch_semitones = 12.0; // +1 octave up
        gd.reverse_prob = 0.5;
        gd.spray = 0.6;
        gd.feedback = 0.88; // Max feedback
        gd.mix = 0.65;
        gd.reset();

        let mut l = [0.0_f32; 256];
        let mut r = [0.0_f32; 256];
        let mut peak = 0.0_f32;
        let mut wet_tail_energy = 0.0_f32;

        for blk in 0..120 {
            for i in 0..256 {
                let t = (blk * 256 + i) as f32 / 48_000.0;
                // Burst for first 0.25 s, then silence to verify feedback tail stability
                let x = if blk < 48 { (TAU * 440.0 * t).sin() * 0.5 } else { 0.0 };
                l[i] = x;
                r[i] = x * 0.8;
            }
            gd.process_stereo(&mut l, &mut r);
            for i in 0..256 {
                assert!(l[i].is_finite() && r[i].is_finite());
                peak = peak.max(l[i].abs()).max(r[i].abs());
                if blk >= 55 && blk < 90 {
                    wet_tail_energy += l[i] * l[i] + r[i] * r[i];
                }
            }
        }
        assert!(peak <= 1.0, "GrainDelay exceeded 1.0: peak={peak}");
        assert!(wet_tail_energy > 1e-2, "GrainDelay produced no audible granular tail");
    }

    #[test]
    fn console_strip_saturation_ceiling_and_sub_tight() {
        let mut cs = SympConsoleStrip::new(48_000.0);
        cs.input_drive = 1.0;
        cs.tape_warmth = 0.9;
        cs.console_glue = 0.85;
        cs.air_band = 0.8;
        cs.sub_tight = 80.0;
        cs.output_ceiling = 0.85;

        let mut l = [0.0_f32; 512];
        let mut r = [0.0_f32; 512];
        for i in 0..512 {
            let t = i as f32 / 48_000.0;
            // Hot input signal + DC offset
            l[i] = 0.35 + 1.8 * (TAU * 220.0 * t).sin();
            r[i] = -0.35 + 1.8 * (TAU * 330.0 * t).sin();
        }
        cs.process_stereo(&mut l, &mut r);

        let mut peak = 0.0_f32;
        for i in 0..512 {
            assert!(l[i].is_finite() && r[i].is_finite());
            peak = peak.max(l[i].abs()).max(r[i].abs());
        }
        assert!(
            peak <= cs.output_ceiling + 1e-5,
            "ConsoleStrip violated output_ceiling {}: peak={peak}",
            cs.output_ceiling
        );
    }

    #[test]
    fn fx_rack_chain_determinism_and_sample_rate_invariance() {
        let mut a = SympFxRack::new(48_000.0);
        let mut b = SympFxRack::new(48_000.0);
        a.reverb_mode = FxReverbMode::Both;
        b.reverb_mode = FxReverbMode::Both;

        let mut al = [0.0_f32; 256];
        let mut ar = [0.0_f32; 256];
        for i in 0..256 {
            let s = (TAU * 330.0 * (i as f32 / 48_000.0)).sin() * 0.4;
            al[i] = s;
            ar[i] = s;
        }
        let mut bl = al;
        let mut br = ar;

        a.process_stereo(&mut al, &mut ar);
        b.process_stereo(&mut bl, &mut br);
        assert_eq!(al, bl);
        assert_eq!(ar, br);

        // 48 kHz vs 96 kHz invariance on full chain
        let mut r48 = SympFxRack::new(48_000.0);
        let mut r96 = SympFxRack::new(96_000.0);
        r48.reverb_mode = FxReverbMode::Space16;
        r96.reverb_mode = FxReverbMode::Space16;

        let mut l48 = [0.0_f32; 256];
        let mut rr48 = [0.0_f32; 256];
        let mut l96 = [0.0_f32; 512];
        let mut rr96 = [0.0_f32; 512];
        let mut e48 = 0.0_f32;
        let mut e96 = 0.0_f32;

        for blk in 0..16 {
            for i in 0..256 {
                let t = (blk * 256 + i) as f32 / 48_000.0;
                let s = (TAU * 440.0 * t).sin() * 0.45;
                l48[i] = s;
                rr48[i] = s;
            }
            for i in 0..512 {
                let t = (blk * 512 + i) as f32 / 96_000.0;
                let s = (TAU * 440.0 * t).sin() * 0.45;
                l96[i] = s;
                rr96[i] = s;
            }
            r48.process_stereo(&mut l48, &mut rr48);
            r96.process_stereo(&mut l96, &mut rr96);
            for &s in &l48 {
                assert!(s.is_finite() && s.abs() <= 1.0);
                e48 += s * s;
            }
            for &s in &l96 {
                assert!(s.is_finite() && s.abs() <= 1.0);
                e96 += s * s;
            }
        }
        let rms48 = (e48 / (16.0 * 256.0)).sqrt();
        let rms96 = (e96 / (16.0 * 512.0)).sqrt();
        assert!(rms48 > 0.02 && rms96 > 0.02);
        let ratio = (rms48 / rms96).max(rms96 / rms48);
        assert!(ratio < 1.5, "FX rack sample rate RMS diverged: rms48={rms48}, rms96={rms96}");
    }
}
