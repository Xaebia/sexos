//! Project SYMP — Six Classic & Boutique Analog/Hybrid Polysynth & Monosynth Engines (`swtd_poly.rs`).
//!
//! Clean-room Rust DSP ports inspired by MPL-2.0 classic & boutique analog/hybrid synthesizer
//! architectures:
//! 1. `SympOffworldEngine`   (`"org.symp.offworld"`,   `"SYMP Horizon"`,   `"Analog Poly"`)  — 8-voice dual-layer cinematic brass/strings poly with dual HPF+LPF, audio-rate ring mod, expression brilliance, ribbon glide, ensemble chorus & plate reverb.
//! 2. `SympMuse8Engine`      (`"org.symp.muse8"`,      `"SYMP Dualis"`,     `"Analog Poly"`)  — 8-voice bi-timbral analog poly with dual discrete VCOs + sub/mod osc, 24 dB Ladder + 12 dB SVF serial/parallel/stereo pair, FM/PWM, and stereo diffusion delay.
//! 3. `SympSub37Engine`      (`"org.symp.sub37"`,      `"SYMP Monolith"`,     `"Analog Mono"`)  — Paraphonic 2-voice / mono analog powerhouse with dual morphing VCOs, sub + noise, MultiDrive saturating 6/12/18/24 dB ladder, looping DAHDSR envelopes, and glide.
//! 4. `SympSupersaw98Engine` (`"org.symp.supersaw98"`, `"SYMP SwarmSaw"`,`"Digital Poly"`) — 8-voice late-90s 7-oscillator detuned Supersaw + Feedback Oscillator + Cross-Mod + 12/24 dB resonant filter + stereo chorus & trance delay.
//! 5. `SympBinauralGEngine`  (`"org.symp.binaural_g"`, `"SYMP Binaura"`, `"Hybrid Poly"`)  — 8-super-voice true binaural dual-channel hybrid poly with separate L/R DDS wave-morphing & filter paths, binaural phase/pan spread, dual-layer blend, chorus & plate reverb.
//! 6. `SympAcid101Engine`    (`"org.symp.acid101"`,    `"SYMP Acidic"`,   `"Analog Mono"`)  — Classic single-VCO + sub-octave + PWM + noise + screaming self-oscillating 24 dB resonant filter + velocity accent & legato slide acid machine.
//!
//! Hard real-time & numerical invariants:
//! - Zero external crate dependencies beyond `symp-model` and internal `symp-dsp` primitives.
//! - Strict 0 heap allocations in `process()`, `set_param()`, `load_preset()`, `set_sample_rate()`, and `reset()`.
//! - Sample-rate-invariant envelopes, filters, and delay taps across 44.1 kHz, 48 kHz, and 96 kHz.
//! - Bit-deterministic (`DetRng`), finite, bounded stereo output (`peak <= 1.0`).

use alloc::{boxed::Box};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument};

use crate::primitives::{Adaa1Tanh, CytomicSvf, PlateReverb, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::space::soft_limit;

const POLY_VOICES: usize = 8;
const CHORUS_BUF_LEN: usize = 2048;
const CHORUS_BUF_MASK: usize = CHORUS_BUF_LEN - 1;
const DELAY_BUF_LEN: usize = 16384;
const DELAY_BUF_MASK: usize = DELAY_BUF_LEN - 1;
const DIFF_AP_LEN: usize = 1024;
const DIFF_AP_MASK: usize = DIFF_AP_LEN - 1;
const FB_OSC_BUF_LEN: usize = 2048;
const FB_OSC_BUF_MASK: usize = FB_OSC_BUF_LEN - 1;

// ============================================================================
// Shared Zero-Allocation DSP Building Blocks
// ============================================================================

#[inline]
fn poly_blep(t: f32, dt: f32) -> f32 {
    if t < dt {
        let u = t / dt;
        u + u - u * u - 1.0
    } else if t > 1.0 - dt {
        let u = (t - 1.0) / dt;
        u * u + u + u + 1.0
    } else {
        0.0
    }
}

#[inline]
fn fast_tanh_pade(x: f32) -> f32 {
    if x > 3.0 {
        1.0
    } else if x < -3.0 {
        -1.0
    } else {
        let x2 = x * x;
        x * (27.0 + x2) / (27.0 + 9.0 * x2)
    }
}

#[inline]
fn semitones_ratio(semi: f32) -> f32 {
    2.0_f32.powf(semi * (1.0 / 12.0))
}

#[inline]
fn cents_ratio(cents: f32) -> f32 {
    2.0_f32.powf(cents * (1.0 / 1200.0))
}

#[inline]
fn exp_coeff(time_s: f32, sr: f32) -> f32 {
    let samples = (time_s.max(0.0005) * sr).max(1.0);
    1.0 - (-1.0 / samples).exp()
}

/// Band-limited PolyBLEP multi-waveform oscillator with continuous wave morph and hard sync.
#[derive(Debug, Clone, Copy)]
struct BlepOsc {
    phase: f32,
    tri_int: f32,
}

impl BlepOsc {
    const fn new() -> Self {
        Self {
            phase: 0.0,
            tri_int: 0.0,
        }
    }

    fn reset(&mut self, phase: f32) {
        self.phase = phase.rem_euclid(1.0);
        self.tri_int = 0.0;
    }

    #[inline]
    fn advance(&mut self, freq_hz: f32, sr: f32) -> (f32, f32, bool) {
        let dt = (freq_hz / sr).clamp(1e-6, 0.46);
        let p = self.phase;
        self.phase += dt;
        let wrapped = self.phase >= 1.0;
        if wrapped {
            self.phase -= self.phase.floor();
        }
        (p, dt, wrapped)
    }

    #[inline]
    fn eval_saw(p: f32, dt: f32) -> f32 {
        let mut y = 2.0 * p - 1.0;
        y -= poly_blep(p, dt);
        y
    }

    #[inline]
    fn eval_pulse(p: f32, dt: f32, pw: f32) -> f32 {
        let w = pw.clamp(0.05, 0.95);
        let mut y = if p < w { 1.0 } else { -1.0 };
        y += poly_blep(p, dt);
        let mut p2 = p - w;
        if p2 < 0.0 {
            p2 += 1.0;
        }
        y -= poly_blep(p2, dt);
        // DC offset compensation
        y - (2.0 * w - 1.0)
    }

    #[inline]
    fn eval_tri(&mut self, p: f32, dt: f32) -> f32 {
        let sq = Self::eval_pulse(p, dt, 0.5);
        self.tri_int = self.tri_int * (1.0 - 0.5 * dt) + 4.0 * dt * sq;
        self.tri_int.clamp(-1.2, 1.2)
    }

    #[inline]
    fn next_saw(&mut self, freq_hz: f32, sr: f32) -> f32 {
        let (p, dt, _) = self.advance(freq_hz, sr);
        Self::eval_saw(p, dt)
    }

    #[inline]
    fn next_pulse(&mut self, freq_hz: f32, sr: f32, pw: f32) -> f32 {
        let (p, dt, _) = self.advance(freq_hz, sr);
        Self::eval_pulse(p, dt, pw)
    }

    #[inline]
    fn next_sine(&mut self, freq_hz: f32, sr: f32) -> f32 {
        let (p, _, _) = self.advance(freq_hz, sr);
        (p * TAU).sin()
    }

    #[inline]
    fn next_tri(&mut self, freq_hz: f32, sr: f32) -> f32 {
        let (p, dt, _) = self.advance(freq_hz, sr);
        self.eval_tri(p, dt)
    }

    /// Continuous morph: 0.0 = Tri, 0.33 = Saw, 0.67 = Square, 1.0 = Narrow Pulse.
    #[inline]
    fn next_morph(&mut self, freq_hz: f32, sr: f32, shape: f32, pw_mod: f32) -> (f32, bool) {
        let (p, dt, wrapped) = self.advance(freq_hz, sr);
        let s = shape.clamp(0.0, 1.0) * 3.0;
        let out = if s < 1.0 {
            let tri = self.eval_tri(p, dt);
            let saw = Self::eval_saw(p, dt);
            tri + (saw - tri) * s
        } else if s < 2.0 {
            let saw = Self::eval_saw(p, dt);
            let sq = Self::eval_pulse(p, dt, (0.5 + pw_mod * 0.35).clamp(0.08, 0.92));
            saw + (sq - saw) * (s - 1.0)
        } else {
            let t = s - 2.0;
            let pw = (0.5 - 0.38 * t + pw_mod * 0.25).clamp(0.06, 0.94);
            Self::eval_pulse(p, dt, pw)
        };
        (out, wrapped)
    }

    /// DDS hybrid morph: Sine -> Tri -> Saw -> Harmonic Wavefold -> Pulse.
    #[inline]
    fn next_dds_morph(&mut self, freq_hz: f32, sr: f32, morph: f32, phase_offset: f32) -> f32 {
        let (p_raw, dt, _) = self.advance(freq_hz, sr);
        let p = (p_raw + phase_offset).rem_euclid(1.0);
        let m = morph.clamp(0.0, 1.0) * 4.0;
        if m < 1.0 {
            let sin = (p * TAU).sin();
            let tri = 1.0 - 4.0 * (p - 0.5).abs();
            sin + (tri - sin) * m
        } else if m < 2.0 {
            let tri = 1.0 - 4.0 * (p - 0.5).abs();
            let saw = Self::eval_saw(p, dt);
            tri + (saw - tri) * (m - 1.0)
        } else if m < 3.0 {
            let saw = Self::eval_saw(p, dt);
            let fold = ((p * TAU).sin() * 2.4 + 0.4 * (p * TAU * 3.0).sin()).sin();
            saw + (fold - saw) * (m - 2.0)
        } else {
            let fold = ((p * TAU).sin() * 2.4 + 0.4 * (p * TAU * 3.0).sin()).sin();
            let pulse = Self::eval_pulse(p, dt, 0.28);
            fold + (pulse - fold) * (m - 3.0)
        }
    }
}

/// 4-Pole Saturating Transistor Ladder Filter with selectable 6 / 12 / 18 / 24 dB slopes
/// and MultiDrive OTA/FET post-stage saturation.
#[derive(Debug, Clone, Copy)]
struct Ladder4Pole {
    s: [f32; 4],
    denormal: f32,
}

impl Ladder4Pole {
    const fn new() -> Self {
        Self {
            s: [0.0; 4],
            denormal: 1e-18,
        }
    }

    fn clear(&mut self) {
        self.s = [0.0; 4];
    }

    /// `slope`: 0 = 6 dB, 1 = 12 dB, 2 = 18 dB, 3 = 24 dB.
    /// `res`: `0.0..=1.0` (self-oscillates cleanly near 0.92..1.0).
    #[inline]
    fn process(&mut self, x: f32, cutoff_hz: f32, res: f32, slope: u8, drive: f32, sr: f32) -> f32 {
        self.denormal = -self.denormal;
        let fc = cutoff_hz.clamp(22.0, sr * 0.43);
        let g = (PI * fc / sr).tan().min(0.92);
        let g_inv = g / (1.0 + g);
        // Scale feedback for slope stability while preserving strong resonance in all modes
        let k = res.clamp(0.0, 1.0) * 3.92;
        let drv = 1.0 + drive.clamp(0.0, 1.0) * 3.2;

        // Zero-delay approximate feedback compensation (1-iteration implicit solve)
        let g4 = g_inv * g_inv * g_inv * g_inv;
        let s_sum = g_inv * g_inv * g_inv * self.s[0]
            + g_inv * g_inv * self.s[1]
            + g_inv * self.s[2]
            + self.s[3];
        let u_lin = (x * drv - k * s_sum) / (1.0 + k * g4);
        let mut v = fast_tanh_pade(u_lin + self.denormal);

        for i in 0..4 {
            let y = (v - self.s[i]) * g_inv + self.s[i];
            self.s[i] = y + (v - self.s[i]) * g_inv;
            // Subtle per-stage transistor nonlinearity keeps self-oscillation bounded & warm
            v = fast_tanh_pade(y);
        }

        let raw = match slope {
            0 => self.s[0],
            1 => self.s[1],
            2 => self.s[2],
            _ => self.s[3],
        };

        // Post-filter MultiDrive asymmetric FET/OTA saturation
        if drive > 0.01 {
            let boosted = raw * (1.0 + drive * 2.0);
            fast_tanh_pade(boosted + 0.08 * drive * boosted * boosted)
                / (1.0 + 0.55 * drive)
        } else {
            raw
        }
    }
}

/// Sample-rate-invariant DAHDSR Envelope with optional Loop mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EnvStage {
    Idle,
    Delay,
    Attack,
    Hold,
    Decay,
    Sustain,
    Release,
}

#[derive(Debug, Clone, Copy)]
struct DahdsrEnv {
    stage: EnvStage,
    level: f32,
    timer: f32,
}

impl DahdsrEnv {
    const fn new() -> Self {
        Self {
            stage: EnvStage::Idle,
            level: 0.0,
            timer: 0.0,
        }
    }

    fn reset(&mut self) {
        self.stage = EnvStage::Idle;
        self.level = 0.0;
        self.timer = 0.0;
    }

    fn trigger(&mut self, delay_s: f32) {
        self.timer = delay_s.max(0.0);
        self.stage = if delay_s > 0.0005 {
            EnvStage::Delay
        } else {
            EnvStage::Attack
        };
    }

    fn release(&mut self) {
        if self.stage != EnvStage::Idle {
            self.stage = EnvStage::Release;
        }
    }

    #[inline]
    fn is_active(&self) -> bool {
        self.stage != EnvStage::Idle
    }

    #[inline]
    fn next(
        &mut self,
        attack_s: f32,
        hold_s: f32,
        decay_s: f32,
        sustain: f32,
        release_s: f32,
        loop_env: bool,
        sr: f32,
    ) -> f32 {
        let dt = 1.0 / sr;
        let sus = sustain.clamp(0.0, 1.0);
        match self.stage {
            EnvStage::Idle => {
                self.level = 0.0;
            }
            EnvStage::Delay => {
                self.timer -= dt;
                if self.timer <= 0.0 {
                    self.stage = EnvStage::Attack;
                }
            }
            EnvStage::Attack => {
                let c = exp_coeff(attack_s.max(0.0008) * 0.35, sr);
                self.level += c * (1.08 - self.level);
                if self.level >= 1.0 {
                    self.level = 1.0;
                    if hold_s > 0.0005 {
                        self.timer = hold_s;
                        self.stage = EnvStage::Hold;
                    } else {
                        self.stage = EnvStage::Decay;
                    }
                }
            }
            EnvStage::Hold => {
                self.level = 1.0;
                self.timer -= dt;
                if self.timer <= 0.0 {
                    self.stage = EnvStage::Decay;
                }
            }
            EnvStage::Decay => {
                let c = exp_coeff(decay_s.max(0.002) * 0.35, sr);
                self.level += c * (sus - self.level);
                if (self.level - sus).abs() < 0.002 {
                    self.level = sus;
                    if loop_env {
                        self.stage = EnvStage::Attack;
                    } else {
                        self.stage = EnvStage::Sustain;
                    }
                }
            }
            EnvStage::Sustain => {
                if loop_env {
                    self.stage = EnvStage::Attack;
                } else {
                    self.level += exp_coeff(0.015, sr) * (sus - self.level);
                }
            }
            EnvStage::Release => {
                let c = exp_coeff(release_s.max(0.004) * 0.35, sr);
                self.level -= c * self.level;
                if self.level < 1e-4 {
                    self.level = 0.0;
                    self.stage = EnvStage::Idle;
                }
            }
        }
        self.level
    }
}

/// Zero-allocation Stereo Ensemble Chorus (quadrature modulated dual delay lines).
#[derive(Clone)]
struct StereoChorus {
    buf_l: [f32; CHORUS_BUF_LEN],
    buf_r: [f32; CHORUS_BUF_LEN],
    write_idx: usize,
    phase: f32,
    sr: f32,
}

impl StereoChorus {
    fn new(sr: f32) -> Self {
        Self {
            buf_l: [0.0; CHORUS_BUF_LEN],
            buf_r: [0.0; CHORUS_BUF_LEN],
            write_idx: 0,
            phase: 0.0,
            sr: sr.max(8000.0),
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
    }

    fn clear(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.phase = 0.0;
    }

    #[inline]
    fn read_linear(buf: &[f32; CHORUS_BUF_LEN], w: usize, delay: f32) -> f32 {
        let d = delay.clamp(2.0, (CHORUS_BUF_LEN - 4) as f32);
        let fl = d.floor();
        let i0 = w.wrapping_sub(fl as usize) & CHORUS_BUF_MASK;
        let i1 = w.wrapping_sub(fl as usize + 1) & CHORUS_BUF_MASK;
        let frac = d - fl;
        buf[i0] + frac * (buf[i1] - buf[i0])
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, rate_hz: f32, depth_ms: f32, mix: f32) -> (f32, f32) {
        self.buf_l[self.write_idx] = in_l;
        self.buf_r[self.write_idx] = in_r;

        self.phase += rate_hz / self.sr;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }
        let s1 = (self.phase * TAU).sin();
        let s2 = ((self.phase + 0.3333) * TAU).sin();
        let s3 = ((self.phase + 0.6667) * TAU).sin();

        let ms = self.sr * 0.001;
        let base = 7.5 * ms;
        let dep = depth_ms.clamp(0.2, 6.0) * ms;

        let wet_l = 0.55 * Self::read_linear(&self.buf_l, self.write_idx, base + dep * s1)
            + 0.45 * Self::read_linear(&self.buf_r, self.write_idx, base * 1.18 + dep * 0.8 * s2);
        let wet_r = 0.55 * Self::read_linear(&self.buf_r, self.write_idx, base + dep * s3)
            + 0.45 * Self::read_linear(&self.buf_l, self.write_idx, base * 1.15 - dep * 0.8 * s1);

        self.write_idx = (self.write_idx + 1) & CHORUS_BUF_MASK;
        let m = mix.clamp(0.0, 1.0);
        (in_l * (1.0 - 0.45 * m) + wet_l * m, in_r * (1.0 - 0.45 * m) + wet_r * m)
    }
}

/// Small zero-allocation allpass diffuser for Stereo Diffusion Delay.
#[derive(Clone)]
struct MiniAllpass {
    buf: [f32; DIFF_AP_LEN],
    idx: usize,
    delay: usize,
}

impl MiniAllpass {
    fn new(delay: usize) -> Self {
        Self {
            buf: [0.0; DIFF_AP_LEN],
            idx: 0,
            delay: delay.clamp(4, DIFF_AP_LEN - 4),
        }
    }

    fn set_delay(&mut self, delay: usize) {
        self.delay = delay.clamp(4, DIFF_AP_LEN - 4);
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
    }

    #[inline]
    fn process(&mut self, x: f32, g: f32) -> f32 {
        let r = self.idx.wrapping_sub(self.delay) & DIFF_AP_MASK;
        let d = self.buf[r];
        let v = x + g * d;
        self.buf[self.idx] = v;
        self.idx = (self.idx + 1) & DIFF_AP_MASK;
        d - g * v
    }
}

/// Zero-allocation Stereo Diffusion & Ping-Pong Delay.
#[derive(Clone)]
struct StereoDiffusionDelay {
    buf_l: [f32; DELAY_BUF_LEN],
    buf_r: [f32; DELAY_BUF_LEN],
    write_idx: usize,
    ap_l: MiniAllpass,
    ap_r: MiniAllpass,
    lp_l: f32,
    lp_r: f32,
    sr: f32,
}

impl StereoDiffusionDelay {
    fn new(sr: f32) -> Self {
        let mut d = Self {
            buf_l: [0.0; DELAY_BUF_LEN],
            buf_r: [0.0; DELAY_BUF_LEN],
            write_idx: 0,
            ap_l: MiniAllpass::new(193),
            ap_r: MiniAllpass::new(269),
            lp_l: 0.0,
            lp_r: 0.0,
            sr: sr.max(8000.0),
        };
        d.set_sample_rate(sr);
        d
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        let ratio = self.sr / 48_000.0;
        self.ap_l.set_delay((193.0 * ratio) as usize);
        self.ap_r.set_delay((269.0 * ratio) as usize);
    }

    fn clear(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.ap_l.clear();
        self.ap_r.clear();
        self.lp_l = 0.0;
        self.lp_r = 0.0;
    }

    #[inline]
    fn process(
        &mut self,
        in_l: f32,
        in_r: f32,
        time_l_ms: f32,
        time_r_ms: f32,
        feedback: f32,
        diffusion: f32,
        ping_pong: bool,
        mix: f32,
    ) -> (f32, f32) {
        let dl = (time_l_ms * 0.001 * self.sr).clamp(16.0, (DELAY_BUF_LEN - 8) as f32) as usize;
        let dr = (time_r_ms * 0.001 * self.sr).clamp(16.0, (DELAY_BUF_LEN - 8) as f32) as usize;

        let rl = self.buf_l[self.write_idx.wrapping_sub(dl) & DELAY_BUF_MASK];
        let rr = self.buf_r[self.write_idx.wrapping_sub(dr) & DELAY_BUF_MASK];

        let damp_a = (-TAU * 4200.0 / self.sr).exp().clamp(0.05, 0.96);
        self.lp_l = (1.0 - damp_a) * rl + damp_a * self.lp_l;
        self.lp_r = (1.0 - damp_a) * rr + damp_a * self.lp_r;

        let diff_g = (diffusion.clamp(0.0, 1.0) * 0.62).min(0.65);
        let dl_out = if diff_g > 0.01 {
            self.ap_l.process(self.lp_l, diff_g)
        } else {
            self.lp_l
        };
        let dr_out = if diff_g > 0.01 {
            self.ap_r.process(self.lp_r, diff_g)
        } else {
            self.lp_r
        };

        let fb = feedback.clamp(0.0, 0.85);
        let (wl, wr) = if ping_pong {
            (
                fast_tanh_pade(in_l + dr_out * fb),
                fast_tanh_pade(in_r + dl_out * fb),
            )
        } else {
            (
                fast_tanh_pade(in_l + dl_out * fb),
                fast_tanh_pade(in_r + dr_out * fb),
            )
        };

        self.buf_l[self.write_idx] = wl;
        self.buf_r[self.write_idx] = wr;
        self.write_idx = (self.write_idx + 1) & DELAY_BUF_MASK;

        let m = mix.clamp(0.0, 1.0);
        (in_l + dl_out * m, in_r + dr_out * m)
    }
}

/// Helper to select a voice for polyphonic allocation (free voice, else quietest/oldest).
#[inline]
fn alloc_poly_voice<const N: usize>(active: &[bool; N], env_levels: &[f32; N], ages: &[u64; N]) -> usize {
    for i in 0..N {
        if !active[i] {
            return i;
        }
    }
    let mut best = 0;
    let mut best_score = f32::MAX;
    for i in 0..N {
        let score = env_levels[i] + (ages[i] as f32) * 1e-9;
        if score < best_score {
            best_score = score;
            best = i;
        }
    }
    best
}

// ============================================================================
// 1. SympOffworldEngine — Dual-Layer Cinematic Brass & Strings Poly
// ============================================================================

pub const OFFWORLD_PARAM_COUNT: usize = 20;
pub const OFFWORLD_PRESET_COUNT: usize = 12;

pub const OFFWORLD_PARAM_SPECS: [ParamSpec; OFFWORLD_PARAM_COUNT] = [
    ParamSpec::new(0, "Layer Mix", "Osc", 0.0, 1.0, 0.50, "", false),
    ParamSpec::new(1, "Layer A Wave", "Osc", 0.0, 2.0, 0.0, "", true),
    ParamSpec::new(2, "Layer B Wave", "Osc", 0.0, 2.0, 2.0, "", true),
    ParamSpec::new(3, "Layer B Semi", "Osc", -24.0, 24.0, 0.0, "st", false),
    ParamSpec::new(4, "Layer Detune", "Osc", 0.0, 50.0, 12.0, "ct", false),
    ParamSpec::new(5, "Pulse Width", "Osc", 0.10, 0.90, 0.50, "", false),
    ParamSpec::new(6, "Sub Level", "Osc", 0.0, 1.0, 0.30, "", false),
    ParamSpec::new(7, "HPF Cutoff", "Filter", 20.0, 4000.0, 85.0, "Hz", false),
    ParamSpec::new(8, "LPF Cutoff", "Filter", 80.0, 16000.0, 1800.0, "Hz", false),
    ParamSpec::new(9, "Filter Res", "Filter", 0.0, 0.92, 0.28, "", false),
    ParamSpec::new(10, "Filter Env Amt", "Filter", -1.0, 1.0, 0.55, "", false),
    ParamSpec::new(11, "Ring Mod Mix", "Ring", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(12, "Ring Mod Freq", "Ring", 20.0, 2000.0, 220.0, "Hz", false),
    ParamSpec::new(13, "Ring Mod Decay", "Ring", 0.02, 4.0, 0.65, "s", false),
    ParamSpec::new(14, "Amp Attack", "Env", 0.002, 3.0, 0.35, "s", false),
    ParamSpec::new(15, "Amp Release", "Env", 0.02, 6.0, 1.40, "s", false),
    ParamSpec::new(16, "Ribbon Glide", "Expr", 0.0, 1.5, 0.08, "s", false),
    ParamSpec::new(17, "Chorus Mix", "FX", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(18, "Reverb Mix", "FX", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(19, "Master Gain", "Out", 0.0, 1.0, 0.80, "", false),
];

#[derive(Debug, Clone, Copy)]
pub struct OffworldPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub values: [f32; OFFWORLD_PARAM_COUNT],
}

pub const OFFWORLD_PRESETS: [OffworldPreset; OFFWORLD_PRESET_COUNT] = [
    OffworldPreset {
        name: "Offworld Brass Swell",
        category: "Brass",
        values: [0.52, 0.0, 2.0, 0.0, 14.0, 0.45, 0.32, 70.0, 1100.0, 0.32, 0.68, 0.0, 180.0, 0.5, 0.42, 1.6, 0.12, 0.48, 0.52, 0.82],
    },
    OffworldPreset {
        name: "Rainy Noir Strings",
        category: "Strings",
        values: [0.58, 0.0, 0.0, 12.0, 18.0, 0.50, 0.20, 140.0, 2400.0, 0.22, 0.40, 0.0, 240.0, 0.6, 0.65, 2.4, 0.08, 0.62, 0.58, 0.80],
    },
    OffworldPreset {
        name: "Ring-Mod Cathedral",
        category: "Pad",
        values: [0.50, 1.0, 0.0, 7.0, 10.0, 0.35, 0.25, 110.0, 3200.0, 0.36, 0.45, 0.62, 310.0, 1.4, 0.28, 2.8, 0.15, 0.45, 0.68, 0.78],
    },
    OffworldPreset {
        name: "Tears Lead Ribbon",
        category: "Lead",
        values: [0.46, 0.0, 1.0, 0.0, 9.0, 0.38, 0.28, 95.0, 2200.0, 0.40, 0.62, 0.08, 420.0, 0.35, 0.08, 0.85, 0.32, 0.40, 0.48, 0.82],
    },
    OffworldPreset {
        name: "Warm Dual-Layer Pad",
        category: "Pad",
        values: [0.55, 2.0, 0.0, -12.0, 16.0, 0.55, 0.35, 60.0, 1500.0, 0.20, 0.38, 0.0, 200.0, 0.5, 0.75, 2.6, 0.05, 0.58, 0.55, 0.80],
    },
    OffworldPreset {
        name: "Golden Horizon Brass",
        category: "Brass",
        values: [0.50, 0.0, 0.0, 0.0, 11.0, 0.50, 0.40, 55.0, 1400.0, 0.35, 0.72, 0.0, 160.0, 0.4, 0.22, 1.2, 0.06, 0.42, 0.45, 0.82],
    },
    OffworldPreset {
        name: "Hollow Glass Bells",
        category: "Keys",
        values: [0.60, 1.0, 1.0, 12.0, 6.0, 0.18, 0.10, 320.0, 4800.0, 0.48, 0.52, 0.55, 880.0, 0.45, 0.008, 1.8, 0.02, 0.38, 0.56, 0.78],
    },
    OffworldPreset {
        name: "Dark Cinema Drone",
        category: "Drone",
        values: [0.50, 0.0, 2.0, -12.0, 22.0, 0.42, 0.55, 40.0, 720.0, 0.42, 0.50, 0.22, 92.0, 2.2, 0.90, 3.2, 0.25, 0.52, 0.65, 0.82],
    },
    OffworldPreset {
        name: "Expressive Solo Horn",
        category: "Brass",
        values: [0.42, 0.0, 1.0, 0.0, 7.0, 0.46, 0.25, 80.0, 1600.0, 0.30, 0.60, 0.0, 220.0, 0.3, 0.14, 0.65, 0.18, 0.30, 0.38, 0.84],
    },
    OffworldPreset {
        name: "Shimmering Poly Keys",
        category: "Keys",
        values: [0.54, 2.0, 1.0, 12.0, 10.0, 0.30, 0.18, 180.0, 3600.0, 0.26, 0.58, 0.14, 660.0, 0.25, 0.012, 1.1, 0.03, 0.50, 0.46, 0.80],
    },
    OffworldPreset {
        name: "Analog Choir Sweep",
        category: "Pad",
        values: [0.50, 1.0, 2.0, 7.0, 19.0, 0.26, 0.22, 260.0, 1900.0, 0.52, 0.44, 0.0, 300.0, 0.5, 0.58, 2.2, 0.10, 0.66, 0.60, 0.80],
    },
    OffworldPreset {
        name: "Velvet Sunset Strings",
        category: "Strings",
        values: [0.62, 0.0, 0.0, 0.0, 15.0, 0.50, 0.24, 120.0, 2800.0, 0.18, 0.35, 0.0, 220.0, 0.5, 0.48, 2.0, 0.06, 0.60, 0.50, 0.80],
    },
];

#[derive(Clone, Copy)]
struct OffworldVoice {
    active: bool,
    note: u8,
    velocity: f32,
    age: u64,
    curr_note: f32,
    target_note: f32,
    osc_a: BlepOsc,
    osc_b: BlepOsc,
    sub_osc: BlepOsc,
    ring_osc: BlepOsc,
    hpf_a: CytomicSvf,
    lpf_a: CytomicSvf,
    hpf_b: CytomicSvf,
    lpf_b: CytomicSvf,
    amp_env: DahdsrEnv,
    flt_env: DahdsrEnv,
    ring_env: DahdsrEnv,
    drift_val: f32,
    vib_phase: f32,
    vib_delay: f32,
    pan_l: f32,
    pan_r: f32,
}

impl OffworldVoice {
    const fn new() -> Self {
        Self {
            active: false,
            note: 60,
            velocity: 0.8,
            age: 0,
            curr_note: 60.0,
            target_note: 60.0,
            osc_a: BlepOsc::new(),
            osc_b: BlepOsc::new(),
            sub_osc: BlepOsc::new(),
            ring_osc: BlepOsc::new(),
            hpf_a: CytomicSvf::new(),
            lpf_a: CytomicSvf::new(),
            hpf_b: CytomicSvf::new(),
            lpf_b: CytomicSvf::new(),
            amp_env: DahdsrEnv::new(),
            flt_env: DahdsrEnv::new(),
            ring_env: DahdsrEnv::new(),
            drift_val: 0.0,
            vib_phase: 0.0,
            vib_delay: 0.0,
            pan_l: 0.707,
            pan_r: 0.707,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.osc_a.reset(0.0);
        self.osc_b.reset(0.0);
        self.sub_osc.reset(0.0);
        self.ring_osc.reset(0.0);
        self.hpf_a.clear();
        self.lpf_a.clear();
        self.hpf_b.clear();
        self.lpf_b.clear();
        self.amp_env.reset();
        self.flt_env.reset();
        self.ring_env.reset();
        self.drift_val = 0.0;
        self.vib_phase = 0.0;
        self.vib_delay = 0.0;
    }
}

#[derive(Clone)]
pub struct SympOffworldEngine {
    sr: f32,
    params: [f32; OFFWORLD_PARAM_COUNT],
    cutoff_smooth: Smoother,
    gain_smooth: Smoother,
    voices: [OffworldVoice; POLY_VOICES],
    last_note: f32,
    age_counter: u64,
    pitch_bend_semi: f32,
    expression: f32,
    aftertouch: f32,
    mod_wheel: f32,
    rng: DetRng,
    chorus: StereoChorus,
    reverb: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
}

impl SympOffworldEngine {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut e = Self {
            sr,
            params: OFFWORLD_PRESETS[0].values,
            cutoff_smooth: Smoother::new(OFFWORLD_PRESETS[0].values[8], 8.0, sr),
            gain_smooth: Smoother::new(OFFWORLD_PRESETS[0].values[19], 6.0, sr),
            voices: [OffworldVoice::new(); POLY_VOICES],
            last_note: 60.0,
            age_counter: 0,
            pitch_bend_semi: 0.0,
            expression: 1.0,
            aftertouch: 0.0,
            mod_wheel: 0.0,
            rng: DetRng::new(0x0FF0_0001_57A1_0001),
            chorus: StereoChorus::new(sr),
            reverb: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 15.0),
            dc_r: SrDcBlocker::new(sr, 15.0),
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
        };
        e.load_preset(0);
        e
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let mut active = [false; POLY_VOICES];
        let mut envs = [0.0; POLY_VOICES];
        let mut ages = [0u64; POLY_VOICES];
        for i in 0..POLY_VOICES {
            active[i] = self.voices[i].active;
            envs[i] = self.voices[i].amp_env.level;
            ages[i] = self.voices[i].age;
        }
        let idx = alloc_poly_voice(&active, &envs, &ages);
        self.age_counter += 1;
        let pan_pos = ((idx as f32 / (POLY_VOICES - 1) as f32) - 0.5) * 0.7;
        let angle = (pan_pos + 0.5) * (PI * 0.5);
        let glide = self.params[16];
        let start_note = if glide > 0.005 { self.last_note } else { note as f32 };
        self.last_note = note as f32;

        let v = &mut self.voices[idx];
        v.active = true;
        v.note = note;
        v.velocity = velocity.clamp(0.05, 1.0);
        v.age = self.age_counter;
        v.curr_note = start_note;
        v.target_note = note as f32;
        v.osc_a.reset(self.rng.next_bipolar() * 0.15 + 0.5);
        v.osc_b.reset(self.rng.next_bipolar() * 0.15 + 0.5);
        v.sub_osc.reset(0.0);
        v.ring_osc.reset(0.0);
        v.amp_env.trigger(0.0);
        v.flt_env.trigger(0.0);
        v.ring_env.trigger(0.0);
        v.vib_delay = 0.0;
        v.pan_l = angle.cos();
        v.pan_r = angle.sin();
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.amp_env.release();
                v.flt_env.release();
                v.ring_env.release();
            }
        }
    }
}

impl SympInstrument for SympOffworldEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.offworld"
    }
    fn display_name(&self) -> &'static str {
        "SYMP Horizon"
    }
    fn category(&self) -> &'static str {
        "Analog Poly"
    }
    fn param_specs(&self) -> &'static [ParamSpec] {
        &OFFWORLD_PARAM_SPECS
    }
    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < OFFWORLD_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }
    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < OFFWORLD_PARAM_COUNT {
            let clamped = OFFWORLD_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = clamped;
            if idx == 8 {
                self.cutoff_smooth.set_target(clamped);
            } else if idx == 19 {
                self.gain_smooth.set_target(clamped);
            }
        }
    }
    fn preset_count(&self) -> usize {
        OFFWORLD_PRESET_COUNT
    }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let i = index.min(OFFWORLD_PRESET_COUNT - 1);
        PresetMeta {
            index: i,
            name: OFFWORLD_PRESETS[i].name,
            category: OFFWORLD_PRESETS[i].category,
            author: "SYMP",
        }
    }
    fn load_preset(&mut self, index: usize) {
        let i = index.min(OFFWORLD_PRESET_COUNT - 1);
        self.params = OFFWORLD_PRESETS[i].values;
        self.cutoff_smooth.reset(self.params[8]);
        self.gain_smooth.reset(self.params[19]);
    }
    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.cutoff_smooth.set_time_ms(8.0, self.sr);
        self.gain_smooth.set_time_ms(6.0, self.sr);
        self.chorus.set_sample_rate(self.sr);
        self.reverb.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 15.0);
        self.dc_r.set_sample_rate(self.sr, 15.0);
    }
    fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.last_note = 60.0;
        self.age_counter = 0;
        self.pitch_bend_semi = 0.0;
        self.expression = 1.0;
        self.aftertouch = 0.0;
        self.mod_wheel = 0.0;
        self.rng = DetRng::new(0x0FF0_0001_57A1_0001);
        self.chorus.clear();
        self.reverb.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.sat_l.clear();
        self.sat_r.clear();
        self.cutoff_smooth.reset(self.params[8]);
        self.gain_smooth.reset(self.params[19]);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        let layer_mix = self.params[0];
        let wave_a = self.params[1] as u8;
        let wave_b = self.params[2] as u8;
        let semi_b = self.params[3];
        let detune_c = self.params[4];
        let pw = self.params[5];
        let sub_lvl = self.params[6];
        let hpf_hz = self.params[7];
        let res = self.params[9];
        let f_env_amt = self.params[10];
        let ring_mix = self.params[11];
        let ring_freq = self.params[12];
        let ring_dec = self.params[13];
        let amp_att = self.params[14];
        let amp_rel = self.params[15];
        let glide_s = self.params[16];
        let chorus_mix = self.params[17];
        let reverb_mix = self.params[18];

        let glide_c = if glide_s > 0.002 {
            exp_coeff(glide_s * 0.25, self.sr)
        } else {
            1.0
        };
        let q = 0.707 + res * 7.5;

        for s in 0..n {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= s {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => {
                        if velocity > 0.0 {
                            self.note_on(note, velocity);
                        } else {
                            self.note_off(note);
                        }
                    }
                    SympEventKind::NoteOff { note } => self.note_off(note),
                    SympEventKind::PitchBend { semitones } => self.pitch_bend_semi = semitones,
                    SympEventKind::ChannelPressure { pressure } => {
                        self.aftertouch = pressure.clamp(0.0, 1.0);
                    }
                    SympEventKind::ControlChange { cc, value } => match cc {
                        1 => self.mod_wheel = value.clamp(0.0, 1.0),
                        11 => self.expression = value.clamp(0.0, 1.0),
                        _ => {}
                    },
                    SympEventKind::ParamSet { .. } => {}
                    _ => {}
                }
                ev_idx += 1;
            }

            let base_cut = self.cutoff_smooth.next();
            let master = self.gain_smooth.next();
            let expr_brill = 0.65 + 0.35 * self.expression + 0.55 * self.aftertouch;

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                let a_env = v.amp_env.next(amp_att, 0.0, 0.35, 0.85, amp_rel, false, self.sr);
                if !v.amp_env.is_active() {
                    v.active = false;
                    continue;
                }
                let f_env = v.flt_env.next(
                    (amp_att * 1.15).max(0.015),
                    0.0,
                    0.65,
                    0.45,
                    amp_rel * 0.9,
                    false,
                    self.sr,
                );
                let r_env = v.ring_env.next(0.004, 0.0, ring_dec, 0.0, 0.25, false, self.sr);

                // Smooth ribbon glide + analog drift + delayed vibrato
                v.curr_note += glide_c * (v.target_note - v.curr_note);
                v.drift_val += 0.00015 * (self.rng.next_bipolar() - v.drift_val);
                v.vib_delay = (v.vib_delay + 1.0 / (self.sr * 0.55)).min(1.0);
                v.vib_phase += 5.4 / self.sr;
                if v.vib_phase >= 1.0 {
                    v.vib_phase -= 1.0;
                }
                let vib_st = (v.vib_phase * TAU).sin()
                    * (0.04 * v.vib_delay + 0.35 * self.mod_wheel + 0.18 * self.aftertouch);

                let note_f = v.curr_note + self.pitch_bend_semi + vib_st + v.drift_val * 0.12;
                let freq_a = midi_note_to_hz(note_f) * cents_ratio(-detune_c * 0.5);
                let freq_b = midi_note_to_hz(note_f + semi_b) * cents_ratio(detune_c * 0.5);

                let raw_a = match wave_a {
                    0 => v.osc_a.next_saw(freq_a, self.sr),
                    1 => v.osc_a.next_pulse(freq_a, self.sr, pw),
                    _ => {
                        let (p, dt, _) = v.osc_a.advance(freq_a, self.sr);
                        0.55 * BlepOsc::eval_saw(p, dt) + 0.45 * BlepOsc::eval_pulse(p, dt, pw)
                    }
                };
                let raw_b = match wave_b {
                    0 => v.osc_b.next_saw(freq_b, self.sr),
                    1 => v.osc_b.next_pulse(freq_b, self.sr, (1.0 - pw).clamp(0.1, 0.9)),
                    _ => {
                        let (p, dt, _) = v.osc_b.advance(freq_b, self.sr);
                        0.55 * BlepOsc::eval_saw(p, dt) + 0.45 * BlepOsc::eval_pulse(p, dt, pw)
                    }
                };
                let sub = v.sub_osc.next_sine(freq_a * 0.5, self.sr) * sub_lvl;

                let cut_mod = (f_env * f_env_amt * 3.8 + (v.velocity - 0.5) * 1.2).clamp(-4.0, 5.0);
                let cut_a = (base_cut * expr_brill * 2.0_f32.powf(cut_mod)).clamp(40.0, self.sr * 0.42);
                let cut_b = (base_cut * expr_brill * 2.0_f32.powf(cut_mod * 0.85) * 1.15)
                    .clamp(40.0, self.sr * 0.42);

                let fa = v.lpf_a.process(
                    v.hpf_a.process(raw_a + sub * 0.6, hpf_hz, 0.8, SvfMode::Hp12, self.sr),
                    cut_a,
                    q,
                    SvfMode::Lp24,
                    self.sr,
                );
                let fb = v.lpf_b.process(
                    v.hpf_b.process(raw_b, hpf_hz * 1.1, 0.8, SvfMode::Hp12, self.sr),
                    cut_b,
                    q * 0.92,
                    SvfMode::Lp24,
                    self.sr,
                );

                let mut voice_sig = fa * (1.0 - layer_mix) + fb * layer_mix + sub * 0.25;

                if ring_mix > 0.005 {
                    let rm_f = (ring_freq * (0.5 + 1.5 * r_env)).clamp(15.0, self.sr * 0.40);
                    let carrier = v.ring_osc.next_sine(rm_f, self.sr);
                    let rm_amt = (ring_mix * (0.25 + 0.75 * r_env)).clamp(0.0, 1.0);
                    voice_sig = voice_sig * (1.0 - rm_amt) + (voice_sig * carrier * 1.45) * rm_amt;
                }

                let amp = a_env * (0.35 + 0.65 * v.velocity) * 0.28;
                sum_l += voice_sig * amp * v.pan_l;
                sum_r += voice_sig * amp * v.pan_r;
            }

            let (cl, cr) = self.chorus.process(sum_l, sum_r, 0.42, 2.8, chorus_mix);
            let (rl, rr) = self.reverb.process(cl, cr, 0.72, 0.35);
            let wl = self.dc_l.process(cl * (1.0 - 0.35 * reverb_mix) + rl * reverb_mix * 0.85);
            let wr = self.dc_r.process(cr * (1.0 - 0.35 * reverb_mix) + rr * reverb_mix * 0.85);

            out_l[s] = soft_limit(self.sat_l.process(wl * master * 1.15));
            out_r[s] = soft_limit(self.sat_r.process(wr * master * 1.15));
        }
    }
}

// ============================================================================
// 2. SympMuse8Engine — Bi-Timbral 8-Voice Modern Analog Polysynth
// ============================================================================

pub const MUSE8_PARAM_COUNT: usize = 18;
pub const MUSE8_PRESET_COUNT: usize = 12;

pub const MUSE8_PARAM_SPECS: [ParamSpec; MUSE8_PARAM_COUNT] = [
    ParamSpec::new(0, "Osc1 Shape", "Osc", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(1, "Osc2 Shape", "Osc", 0.0, 1.0, 0.65, "", false),
    ParamSpec::new(2, "Osc2 Semi", "Osc", -24.0, 24.0, 0.0, "st", false),
    ParamSpec::new(3, "Osc2 Detune", "Osc", -50.0, 50.0, 9.0, "ct", false),
    ParamSpec::new(4, "Osc Mix", "Osc", 0.0, 1.0, 0.50, "", false),
    ParamSpec::new(5, "Sub/Mod Level", "Osc", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(6, "FM Amount", "Mod", 0.0, 1.0, 0.05, "", false),
    ParamSpec::new(7, "PWM Depth", "Mod", 0.0, 1.0, 0.20, "", false),
    ParamSpec::new(8, "Ladder Cutoff", "Filter", 40.0, 16000.0, 2200.0, "Hz", false),
    ParamSpec::new(9, "Ladder Res", "Filter", 0.0, 0.95, 0.25, "", false),
    ParamSpec::new(10, "SVF Cutoff", "Filter", 40.0, 16000.0, 4200.0, "Hz", false),
    ParamSpec::new(11, "Filter Route", "Filter", 0.0, 2.0, 2.0, "", true),
    ParamSpec::new(12, "Filter Env Amt", "Filter", -1.0, 1.0, 0.50, "", false),
    ParamSpec::new(13, "Amp Attack", "Env", 0.002, 2.5, 0.02, "s", false),
    ParamSpec::new(14, "Amp Decay", "Env", 0.02, 4.0, 0.65, "s", false),
    ParamSpec::new(15, "Amp Release", "Env", 0.02, 5.0, 0.85, "s", false),
    ParamSpec::new(16, "Diffusion Mix", "FX", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(17, "Master Gain", "Out", 0.0, 1.0, 0.82, "", false),
];

#[derive(Debug, Clone, Copy)]
pub struct Muse8Preset {
    pub name: &'static str,
    pub category: &'static str,
    pub values: [f32; MUSE8_PARAM_COUNT],
}

pub const MUSE8_PRESETS: [Muse8Preset; MUSE8_PRESET_COUNT] = [
    Muse8Preset {
        name: "Bi-Timbral Poly Brass",
        category: "Brass",
        values: [0.34, 0.38, 0.0, 11.0, 0.52, 0.28, 0.0, 0.15, 1400.0, 0.30, 3200.0, 2.0, 0.62, 0.06, 0.55, 0.65, 0.32, 0.82],
    },
    Muse8Preset {
        name: "Dual-Filter Lush Pad",
        category: "Pad",
        values: [0.35, 0.72, 12.0, 14.0, 0.55, 0.30, 0.04, 0.45, 1600.0, 0.26, 2800.0, 2.0, 0.42, 0.55, 1.40, 2.20, 0.52, 0.80],
    },
    Muse8Preset {
        name: "Diffused Analog Keys",
        category: "Keys",
        values: [0.18, 0.66, 0.0, 6.0, 0.48, 0.20, 0.08, 0.22, 2400.0, 0.22, 4600.0, 1.0, 0.55, 0.008, 0.75, 0.90, 0.44, 0.82],
    },
    Muse8Preset {
        name: "Stereo Ladder Pluck",
        category: "Pluck",
        values: [0.33, 0.82, 12.0, 8.0, 0.50, 0.18, 0.06, 0.18, 950.0, 0.40, 2200.0, 2.0, 0.78, 0.003, 0.32, 0.45, 0.46, 0.84],
    },
    Muse8Preset {
        name: "Velvet Detuned Strings",
        category: "Strings",
        values: [0.34, 0.36, 0.0, 18.0, 0.50, 0.22, 0.0, 0.35, 2200.0, 0.18, 3800.0, 2.0, 0.30, 0.42, 1.20, 1.80, 0.40, 0.80],
    },
    Muse8Preset {
        name: "Metallic FM Poly Bell",
        category: "Keys",
        values: [0.05, 0.15, 7.0, 4.0, 0.45, 0.15, 0.58, 0.10, 3400.0, 0.38, 5200.0, 1.0, 0.52, 0.004, 0.95, 1.60, 0.48, 0.80],
    },
    Muse8Preset {
        name: "Warm Sub-Octave Poly",
        category: "Bass",
        values: [0.36, 0.68, -12.0, 7.0, 0.46, 0.55, 0.0, 0.12, 820.0, 0.34, 1800.0, 0.0, 0.65, 0.008, 0.42, 0.40, 0.18, 0.84],
    },
    Muse8Preset {
        name: "Parallel Formant Sweep",
        category: "Pad",
        values: [0.42, 0.88, 0.0, 12.0, 0.52, 0.20, 0.10, 0.55, 1100.0, 0.58, 3100.0, 1.0, 0.48, 0.35, 1.10, 1.70, 0.46, 0.80],
    },
    Muse8Preset {
        name: "Midnight Diffusion Lead",
        category: "Lead",
        values: [0.33, 0.67, 0.0, 9.0, 0.50, 0.32, 0.12, 0.28, 1900.0, 0.42, 4000.0, 0.0, 0.64, 0.015, 0.50, 0.70, 0.50, 0.82],
    },
    Muse8Preset {
        name: "Analog Tape Organ",
        category: "Keys",
        values: [0.08, 0.62, 12.0, 5.0, 0.50, 0.38, 0.04, 0.18, 3000.0, 0.16, 4800.0, 1.0, 0.15, 0.012, 0.80, 0.35, 0.28, 0.82],
    },
    Muse8Preset {
        name: "Crystalline PWM Pad",
        category: "Pad",
        values: [0.70, 0.85, 12.0, 15.0, 0.54, 0.15, 0.05, 0.72, 2600.0, 0.28, 4400.0, 2.0, 0.40, 0.48, 1.30, 2.10, 0.54, 0.80],
    },
    Muse8Preset {
        name: "Deep Horizon Chord",
        category: "Pad",
        values: [0.34, 0.50, -12.0, 16.0, 0.48, 0.42, 0.06, 0.30, 1050.0, 0.35, 2400.0, 2.0, 0.58, 0.28, 1.20, 1.90, 0.50, 0.82],
    },
];

#[derive(Clone, Copy)]
struct Muse8Voice {
    active: bool,
    note: u8,
    velocity: f32,
    age: u64,
    osc1: BlepOsc,
    osc2: BlepOsc,
    sub_osc: BlepOsc,
    ladder: Ladder4Pole,
    svf: CytomicSvf,
    amp_env: DahdsrEnv,
    flt_env: DahdsrEnv,
    lfo_phase: f32,
    pan_l: f32,
    pan_r: f32,
}

impl Muse8Voice {
    const fn new() -> Self {
        Self {
            active: false,
            note: 60,
            velocity: 0.8,
            age: 0,
            osc1: BlepOsc::new(),
            osc2: BlepOsc::new(),
            sub_osc: BlepOsc::new(),
            ladder: Ladder4Pole::new(),
            svf: CytomicSvf::new(),
            amp_env: DahdsrEnv::new(),
            flt_env: DahdsrEnv::new(),
            lfo_phase: 0.0,
            pan_l: 0.707,
            pan_r: 0.707,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.osc1.reset(0.0);
        self.osc2.reset(0.0);
        self.sub_osc.reset(0.0);
        self.ladder.clear();
        self.svf.clear();
        self.amp_env.reset();
        self.flt_env.reset();
        self.lfo_phase = 0.0;
    }
}

#[derive(Clone)]
pub struct SympMuse8Engine {
    sr: f32,
    params: [f32; MUSE8_PARAM_COUNT],
    cut1_smooth: Smoother,
    cut2_smooth: Smoother,
    gain_smooth: Smoother,
    voices: [Muse8Voice; POLY_VOICES],
    age_counter: u64,
    pitch_bend_semi: f32,
    aftertouch: f32,
    rng: DetRng,
    delay: Box<StereoDiffusionDelay>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
}

impl SympMuse8Engine {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut e = Self {
            sr,
            params: MUSE8_PRESETS[0].values,
            cut1_smooth: Smoother::new(MUSE8_PRESETS[0].values[8], 8.0, sr),
            cut2_smooth: Smoother::new(MUSE8_PRESETS[0].values[10], 8.0, sr),
            gain_smooth: Smoother::new(MUSE8_PRESETS[0].values[17], 6.0, sr),
            voices: [Muse8Voice::new(); POLY_VOICES],
            age_counter: 0,
            pitch_bend_semi: 0.0,
            aftertouch: 0.0,
            rng: DetRng::new(0xA1A8_0002_57A1_0002),
            delay: Box::new(StereoDiffusionDelay::new(sr)),
            dc_l: SrDcBlocker::new(sr, 15.0),
            dc_r: SrDcBlocker::new(sr, 15.0),
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
        };
        e.load_preset(0);
        e
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let mut active = [false; POLY_VOICES];
        let mut envs = [0.0; POLY_VOICES];
        let mut ages = [0u64; POLY_VOICES];
        for i in 0..POLY_VOICES {
            active[i] = self.voices[i].active;
            envs[i] = self.voices[i].amp_env.level;
            ages[i] = self.voices[i].age;
        }
        let idx = alloc_poly_voice(&active, &envs, &ages);
        self.age_counter += 1;
        let pan_pos = ((idx as f32 / (POLY_VOICES - 1) as f32) - 0.5) * 0.65;
        let angle = (pan_pos + 0.5) * (PI * 0.5);

        let v = &mut self.voices[idx];
        v.active = true;
        v.note = note;
        v.velocity = velocity.clamp(0.05, 1.0);
        v.age = self.age_counter;
        v.osc1.reset(self.rng.next_bipolar() * 0.1 + 0.5);
        v.osc2.reset(self.rng.next_bipolar() * 0.1 + 0.5);
        v.sub_osc.reset(0.0);
        v.amp_env.trigger(0.0);
        v.flt_env.trigger(0.0);
        v.pan_l = angle.cos();
        v.pan_r = angle.sin();
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.amp_env.release();
                v.flt_env.release();
            }
        }
    }
}

impl SympInstrument for SympMuse8Engine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.muse8"
    }
    fn display_name(&self) -> &'static str {
        "SYMP Dualis"
    }
    fn category(&self) -> &'static str {
        "Analog Poly"
    }
    fn param_specs(&self) -> &'static [ParamSpec] {
        &MUSE8_PARAM_SPECS
    }
    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < MUSE8_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }
    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < MUSE8_PARAM_COUNT {
            let c = MUSE8_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = c;
            match idx {
                8 => self.cut1_smooth.set_target(c),
                10 => self.cut2_smooth.set_target(c),
                17 => self.gain_smooth.set_target(c),
                _ => {}
            }
        }
    }
    fn preset_count(&self) -> usize {
        MUSE8_PRESET_COUNT
    }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let i = index.min(MUSE8_PRESET_COUNT - 1);
        PresetMeta {
            index: i,
            name: MUSE8_PRESETS[i].name,
            category: MUSE8_PRESETS[i].category,
            author: "SYMP",
        }
    }
    fn load_preset(&mut self, index: usize) {
        let i = index.min(MUSE8_PRESET_COUNT - 1);
        self.params = MUSE8_PRESETS[i].values;
        self.cut1_smooth.reset(self.params[8]);
        self.cut2_smooth.reset(self.params[10]);
        self.gain_smooth.reset(self.params[17]);
    }
    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.cut1_smooth.set_time_ms(8.0, self.sr);
        self.cut2_smooth.set_time_ms(8.0, self.sr);
        self.gain_smooth.set_time_ms(6.0, self.sr);
        self.delay.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 15.0);
        self.dc_r.set_sample_rate(self.sr, 15.0);
    }
    fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.age_counter = 0;
        self.pitch_bend_semi = 0.0;
        self.aftertouch = 0.0;
        self.rng = DetRng::new(0xA1A8_0002_57A1_0002);
        self.delay.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.sat_l.clear();
        self.sat_r.clear();
        self.cut1_smooth.reset(self.params[8]);
        self.cut2_smooth.reset(self.params[10]);
        self.gain_smooth.reset(self.params[17]);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        let shape1 = self.params[0];
        let shape2 = self.params[1];
        let semi2 = self.params[2];
        let detune2 = self.params[3];
        let osc_mix = self.params[4];
        let sub_lvl = self.params[5];
        let fm_amt = self.params[6];
        let pwm_dep = self.params[7];
        let res = self.params[9];
        let route = self.params[11] as u8;
        let f_env_amt = self.params[12];
        let amp_att = self.params[13];
        let amp_dec = self.params[14];
        let amp_rel = self.params[15];
        let diff_mix = self.params[16];

        for s in 0..n {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= s {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => {
                        if velocity > 0.0 {
                            self.note_on(note, velocity);
                        } else {
                            self.note_off(note);
                        }
                    }
                    SympEventKind::NoteOff { note } => self.note_off(note),
                    SympEventKind::PitchBend { semitones } => self.pitch_bend_semi = semitones,
                    SympEventKind::ChannelPressure { pressure } => {
                        self.aftertouch = pressure.clamp(0.0, 1.0);
                    }
                    _ => {}
                }
                ev_idx += 1;
            }

            let base_c1 = self.cut1_smooth.next();
            let base_c2 = self.cut2_smooth.next();
            let master = self.gain_smooth.next();
            let at_boost = 1.0 + 0.45 * self.aftertouch;

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                let a_env = v.amp_env.next(amp_att, 0.0, amp_dec, 0.72, amp_rel, false, self.sr);
                if !v.amp_env.is_active() {
                    v.active = false;
                    continue;
                }
                let f_env = v.flt_env.next(
                    (amp_att * 0.8).max(0.004),
                    0.0,
                    amp_dec * 0.85,
                    0.35,
                    amp_rel * 0.8,
                    false,
                    self.sr,
                );

                v.lfo_phase += 1.35 / self.sr;
                if v.lfo_phase >= 1.0 {
                    v.lfo_phase -= 1.0;
                }
                let lfo = (v.lfo_phase * TAU).sin();
                let pw_mod = lfo * pwm_dep;

                let f1_base = midi_note_to_hz(v.note as f32 + self.pitch_bend_semi);
                let f2 = f1_base * semitones_ratio(semi2) * cents_ratio(detune2);
                let (o2, _) = v.osc2.next_morph(f2, self.sr, shape2, pw_mod);
                let f1 = (f1_base * (1.0 + fm_amt * 1.4 * o2)).clamp(15.0, self.sr * 0.44);
                let (o1, _) = v.osc1.next_morph(f1, self.sr, shape1, -pw_mod);
                let sub = v.sub_osc.next_sine(f1_base * 0.5, self.sr) * sub_lvl;

                let mix_in = fast_tanh_pade((o1 * (1.0 - osc_mix) + o2 * osc_mix + sub * 0.55) * 1.25);

                let env_oct = (f_env * f_env_amt * 4.2 + (v.velocity - 0.5) * 1.1).clamp(-4.0, 5.0);
                let c1 = (base_c1 * at_boost * 2.0_f32.powf(env_oct)).clamp(35.0, self.sr * 0.42);
                let c2 = (base_c2 * at_boost * 2.0_f32.powf(env_oct * 0.75)).clamp(35.0, self.sr * 0.42);
                let svf_q = 0.707 + res * 6.0;

                let (vl, vr) = match route {
                    0 => {
                        // Serial: 24 dB Ladder -> 12 dB SVF
                        let f_lad = v.ladder.process(mix_in, c1, res, 3, 0.18, self.sr);
                        let f_ser = v.svf.process(f_lad, c2, svf_q * 0.7, SvfMode::Lp12, self.sr);
                        (f_ser * v.pan_l, f_ser * v.pan_r)
                    }
                    1 => {
                        // Parallel: Ladder + SVF Bandpass/LP blend
                        let f_lad = v.ladder.process(mix_in, c1, res, 3, 0.15, self.sr);
                        let f_svf = v.svf.process(mix_in, c2, svf_q, SvfMode::Lp12, self.sr);
                        let combined = 0.55 * f_lad + 0.45 * f_svf;
                        (combined * v.pan_l, combined * v.pan_r)
                    }
                    _ => {
                        // Stereo Spread: Ladder on Left, SVF on Right (with subtle cross-blend)
                        let f_lad = v.ladder.process(mix_in, c1, res, 3, 0.15, self.sr);
                        let f_svf = v.svf.process(mix_in, c2, svf_q, SvfMode::Lp12, self.sr);
                        (0.78 * f_lad + 0.22 * f_svf, 0.22 * f_lad + 0.78 * f_svf)
                    }
                };

                let amp = a_env * (0.35 + 0.65 * v.velocity) * 0.28;
                sum_l += vl * amp;
                sum_r += vr * amp;
            }

            let (dl, dr) = self.delay.process(sum_l, sum_r, 118.0, 157.0, 0.48, 0.78, true, diff_mix * 0.75);
            let wl = self.dc_l.process(dl);
            let wr = self.dc_r.process(dr);
            out_l[s] = soft_limit(self.sat_l.process(wl * master * 1.15));
            out_r[s] = soft_limit(self.sat_r.process(wr * master * 1.15));
        }
    }
}

// ============================================================================
// 3. SympSub37Engine — Paraphonic 2-Voice / Mono MultiDrive Analog Powerhouse
// ============================================================================

pub const SUB37_PARAM_COUNT: usize = 18;
pub const SUB37_PRESET_COUNT: usize = 12;

pub const SUB37_PARAM_SPECS: [ParamSpec; SUB37_PARAM_COUNT] = [
    ParamSpec::new(0, "Osc1 Wave", "Osc", 0.0, 1.0, 0.34, "", false),
    ParamSpec::new(1, "Osc2 Wave", "Osc", 0.0, 1.0, 0.65, "", false),
    ParamSpec::new(2, "Osc2 Semi", "Osc", -24.0, 24.0, 0.0, "st", false),
    ParamSpec::new(3, "Osc2 Beat", "Osc", -5.0, 5.0, 0.45, "Hz", false),
    ParamSpec::new(4, "Osc Mix", "Mixer", 0.0, 1.0, 0.50, "", false),
    ParamSpec::new(5, "Sub Level", "Mixer", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(6, "Noise Level", "Mixer", 0.0, 1.0, 0.05, "", false),
    ParamSpec::new(7, "Paraphonic Duo", "Voice", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(8, "Filter Cutoff", "Filter", 30.0, 16000.0, 1100.0, "Hz", false),
    ParamSpec::new(9, "Filter Res", "Filter", 0.0, 0.98, 0.35, "", false),
    ParamSpec::new(10, "Filter Slope", "Filter", 0.0, 3.0, 3.0, "", true),
    ParamSpec::new(11, "MultiDrive", "Filter", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(12, "Filter Env Amt", "Filter", -1.0, 1.0, 0.68, "", false),
    ParamSpec::new(13, "Env Loop", "Env", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(14, "Env Attack", "Env", 0.001, 2.0, 0.004, "s", false),
    ParamSpec::new(15, "Env Decay", "Env", 0.01, 4.0, 0.35, "s", false),
    ParamSpec::new(16, "Glide Time", "Voice", 0.0, 0.8, 0.04, "s", false),
    ParamSpec::new(17, "Master Gain", "Out", 0.0, 1.0, 0.84, "", false),
];

#[derive(Debug, Clone, Copy)]
pub struct Sub37Preset {
    pub name: &'static str,
    pub category: &'static str,
    pub values: [f32; SUB37_PARAM_COUNT],
}

pub const SUB37_PRESETS: [Sub37Preset; SUB37_PRESET_COUNT] = [
    Sub37Preset {
        name: "MultiDrive Acid Bass",
        category: "Bass",
        values: [0.35, 0.67, 0.0, 0.6, 0.45, 0.55, 0.04, 0.0, 520.0, 0.62, 3.0, 0.68, 0.78, 0.0, 0.002, 0.28, 0.05, 0.84],
    },
    Sub37Preset {
        name: "Punchy Funk Pluck",
        category: "Bass",
        values: [0.33, 0.85, 0.0, 0.3, 0.48, 0.40, 0.02, 0.0, 680.0, 0.42, 3.0, 0.32, 0.82, 0.0, 0.001, 0.22, 0.02, 0.84],
    },
    Sub37Preset {
        name: "Paraphonic Fifth Lead",
        category: "Lead",
        values: [0.34, 0.66, 7.0, 0.8, 0.52, 0.20, 0.05, 1.0, 1800.0, 0.38, 2.0, 0.40, 0.55, 0.0, 0.012, 0.50, 0.08, 0.82],
    },
    Sub37Preset {
        name: "Sub-Octave Seismic Bass",
        category: "Bass",
        values: [0.08, 0.34, -12.0, 0.4, 0.42, 0.85, 0.0, 0.0, 340.0, 0.25, 3.0, 0.48, 0.62, 0.0, 0.003, 0.40, 0.04, 0.86],
    },
    Sub37Preset {
        name: "Screaming Sync Solo",
        category: "Lead",
        values: [0.35, 0.90, 12.0, 1.5, 0.60, 0.15, 0.08, 0.0, 2400.0, 0.55, 3.0, 0.75, 0.65, 0.0, 0.008, 0.45, 0.12, 0.82],
    },
    Sub37Preset {
        name: "Looping Filter Pulse",
        category: "Seq",
        values: [0.34, 0.68, 0.0, 0.7, 0.50, 0.45, 0.06, 0.0, 480.0, 0.58, 3.0, 0.45, 0.74, 1.0, 0.015, 0.24, 0.03, 0.84],
    },
    Sub37Preset {
        name: "Warm 12dB Brass Mono",
        category: "Brass",
        values: [0.34, 0.38, 0.0, 0.9, 0.50, 0.30, 0.03, 0.0, 1200.0, 0.30, 1.0, 0.28, 0.60, 0.0, 0.055, 0.65, 0.06, 0.84],
    },
    Sub37Preset {
        name: "Gritty Overdriven Bass",
        category: "Bass",
        values: [0.42, 0.78, -12.0, 1.1, 0.55, 0.65, 0.10, 0.0, 620.0, 0.48, 2.0, 0.88, 0.70, 0.0, 0.002, 0.34, 0.04, 0.82],
    },
    Sub37Preset {
        name: "Hollow Duo Interval",
        category: "Lead",
        values: [0.68, 0.82, 0.0, 0.5, 0.50, 0.25, 0.02, 1.0, 1500.0, 0.32, 1.0, 0.22, 0.48, 0.0, 0.018, 0.55, 0.06, 0.82],
    },
    Sub37Preset {
        name: "Silky Glide Lead",
        category: "Lead",
        values: [0.16, 0.36, 0.0, 0.6, 0.48, 0.22, 0.0, 0.0, 1900.0, 0.35, 0.0, 0.20, 0.42, 0.0, 0.025, 0.60, 0.24, 0.84],
    },
    Sub37Preset {
        name: "Deep Rubber Sub",
        category: "Bass",
        values: [0.02, 0.12, -12.0, 0.2, 0.35, 0.90, 0.0, 0.0, 280.0, 0.32, 3.0, 0.25, 0.58, 0.0, 0.002, 0.30, 0.03, 0.86],
    },
    Sub37Preset {
        name: "Resonant Laser Zap",
        category: "FX",
        values: [0.34, 0.92, 12.0, 2.5, 0.50, 0.20, 0.15, 0.0, 320.0, 0.86, 3.0, 0.55, 0.92, 0.0, 0.001, 0.18, 0.14, 0.80],
    },
];

#[derive(Clone)]
pub struct SympSub37Engine {
    sr: f32,
    params: [f32; SUB37_PARAM_COUNT],
    cutoff_smooth: Smoother,
    gain_smooth: Smoother,
    held_notes: [u8; 8],
    held_count: usize,
    curr_note1: f32,
    curr_note2: f32,
    target_note1: f32,
    target_note2: f32,
    velocity: f32,
    osc1: BlepOsc,
    osc2: BlepOsc,
    sub_osc: BlepOsc,
    ladder: Ladder4Pole,
    amp_env: DahdsrEnv,
    flt_env: DahdsrEnv,
    pitch_bend_semi: f32,
    pink_b: [f32; 3],
    rng: DetRng,
    chorus: StereoChorus,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
}

impl SympSub37Engine {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut e = Self {
            sr,
            params: SUB37_PRESETS[0].values,
            cutoff_smooth: Smoother::new(SUB37_PRESETS[0].values[8], 6.0, sr),
            gain_smooth: Smoother::new(SUB37_PRESETS[0].values[17], 5.0, sr),
            held_notes: [0; 8],
            held_count: 0,
            curr_note1: 48.0,
            curr_note2: 48.0,
            target_note1: 48.0,
            target_note2: 48.0,
            velocity: 0.8,
            osc1: BlepOsc::new(),
            osc2: BlepOsc::new(),
            sub_osc: BlepOsc::new(),
            ladder: Ladder4Pole::new(),
            amp_env: DahdsrEnv::new(),
            flt_env: DahdsrEnv::new(),
            pitch_bend_semi: 0.0,
            pink_b: [0.0; 3],
            rng: DetRng::new(0x5B37_0003_57A1_0003),
            chorus: StereoChorus::new(sr),
            dc_l: SrDcBlocker::new(sr, 15.0),
            dc_r: SrDcBlocker::new(sr, 15.0),
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
        };
        e.load_preset(0);
        e
    }

    fn update_targets(&mut self) {
        if self.held_count == 0 {
            return;
        }
        let duo = self.params[7] >= 0.5;
        if duo && self.held_count >= 2 {
            let mut lo = self.held_notes[0];
            let mut hi = self.held_notes[0];
            for i in 1..self.held_count {
                let n = self.held_notes[i];
                if n < lo {
                    lo = n;
                }
                if n > hi {
                    hi = n;
                }
            }
            self.target_note1 = lo as f32;
            self.target_note2 = hi as f32;
        } else {
            let n = self.held_notes[self.held_count - 1] as f32;
            self.target_note1 = n;
            self.target_note2 = n;
        }
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let was_empty = self.held_count == 0;
        if self.held_count < self.held_notes.len() {
            self.held_notes[self.held_count] = note;
            self.held_count += 1;
        } else {
            self.held_notes[self.held_notes.len() - 1] = note;
        }
        self.velocity = velocity.clamp(0.05, 1.0);
        self.update_targets();
        if was_empty && self.params[16] < 0.004 {
            self.curr_note1 = self.target_note1;
            self.curr_note2 = self.target_note2;
        }
        self.amp_env.trigger(0.0);
        self.flt_env.trigger(0.0);
    }

    fn note_off(&mut self, note: u8) {
        let mut w = 0usize;
        for r in 0..self.held_count {
            if self.held_notes[r] != note {
                self.held_notes[w] = self.held_notes[r];
                w += 1;
            }
        }
        self.held_count = w;
        if self.held_count == 0 {
            self.amp_env.release();
            self.flt_env.release();
        } else {
            self.update_targets();
        }
    }
}

impl SympInstrument for SympSub37Engine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.sub37"
    }
    fn display_name(&self) -> &'static str {
        "SYMP Monolith"
    }
    fn category(&self) -> &'static str {
        "Analog Mono"
    }
    fn param_specs(&self) -> &'static [ParamSpec] {
        &SUB37_PARAM_SPECS
    }
    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < SUB37_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }
    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < SUB37_PARAM_COUNT {
            let c = SUB37_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = c;
            if idx == 8 {
                self.cutoff_smooth.set_target(c);
            } else if idx == 17 {
                self.gain_smooth.set_target(c);
            }
        }
    }
    fn preset_count(&self) -> usize {
        SUB37_PRESET_COUNT
    }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let i = index.min(SUB37_PRESET_COUNT - 1);
        PresetMeta {
            index: i,
            name: SUB37_PRESETS[i].name,
            category: SUB37_PRESETS[i].category,
            author: "SYMP",
        }
    }
    fn load_preset(&mut self, index: usize) {
        let i = index.min(SUB37_PRESET_COUNT - 1);
        self.params = SUB37_PRESETS[i].values;
        self.cutoff_smooth.reset(self.params[8]);
        self.gain_smooth.reset(self.params[17]);
    }
    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.cutoff_smooth.set_time_ms(6.0, self.sr);
        self.gain_smooth.set_time_ms(5.0, self.sr);
        self.chorus.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 15.0);
        self.dc_r.set_sample_rate(self.sr, 15.0);
    }
    fn reset(&mut self) {
        self.held_count = 0;
        self.curr_note1 = 48.0;
        self.curr_note2 = 48.0;
        self.target_note1 = 48.0;
        self.target_note2 = 48.0;
        self.osc1.reset(0.0);
        self.osc2.reset(0.0);
        self.sub_osc.reset(0.0);
        self.ladder.clear();
        self.amp_env.reset();
        self.flt_env.reset();
        self.pitch_bend_semi = 0.0;
        self.pink_b = [0.0; 3];
        self.rng = DetRng::new(0x5B37_0003_57A1_0003);
        self.chorus.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.sat_l.clear();
        self.sat_r.clear();
        self.cutoff_smooth.reset(self.params[8]);
        self.gain_smooth.reset(self.params[17]);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        let w1 = self.params[0];
        let w2 = self.params[1];
        let semi2 = self.params[2];
        let beat2 = self.params[3];
        let osc_mix = self.params[4];
        let sub_lvl = self.params[5];
        let noise_lvl = self.params[6];
        let res = self.params[9];
        let slope = self.params[10] as u8;
        let drive = self.params[11];
        let f_env_amt = self.params[12];
        let loop_env = self.params[13] >= 0.5;
        let att = self.params[14];
        let dec = self.params[15];
        let glide_s = self.params[16];

        let glide_c = if glide_s > 0.002 {
            exp_coeff(glide_s * 0.25, self.sr)
        } else {
            1.0
        };

        for s in 0..n {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= s {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => {
                        if velocity > 0.0 {
                            self.note_on(note, velocity);
                        } else {
                            self.note_off(note);
                        }
                    }
                    SympEventKind::NoteOff { note } => self.note_off(note),
                    SympEventKind::PitchBend { semitones } => self.pitch_bend_semi = semitones,
                    _ => {}
                }
                ev_idx += 1;
            }

            let base_cut = self.cutoff_smooth.next();
            let master = self.gain_smooth.next();

            let a_env = self.amp_env.next(att, 0.005, dec, 0.78, 0.14, false, self.sr);
            let f_env = self.flt_env.next(att, 0.005, dec, 0.25, 0.18, loop_env, self.sr);

            let mono = if self.amp_env.is_active() {
                self.curr_note1 += glide_c * (self.target_note1 - self.curr_note1);
                self.curr_note2 += glide_c * (self.target_note2 - self.curr_note2);

                let f1 = midi_note_to_hz(self.curr_note1 + self.pitch_bend_semi);
                let f2 = (midi_note_to_hz(self.curr_note2 + self.pitch_bend_semi + semi2) + beat2)
                    .clamp(16.0, self.sr * 0.44);

                let (o1, _) = self.osc1.next_morph(f1, self.sr, w1, 0.0);
                let (o2, _) = self.osc2.next_morph(f2, self.sr, w2, 0.0);
                let sub = self.sub_osc.next_pulse(f1 * 0.5, self.sr, 0.5) * sub_lvl;

                // Paul Kellet 3-pole pink noise approximation
                let white = self.rng.next_bipolar();
                self.pink_b[0] = 0.99765 * self.pink_b[0] + white * 0.0990460;
                self.pink_b[1] = 0.96300 * self.pink_b[1] + white * 0.2965164;
                self.pink_b[2] = 0.57000 * self.pink_b[2] + white * 1.0526913;
                let pink = (self.pink_b[0] + self.pink_b[1] + self.pink_b[2] + white * 0.1848) * 0.25;

                let mix_in = o1 * (1.0 - osc_mix) + o2 * osc_mix + sub * 0.65 + pink * noise_lvl;
                let env_oct = (f_env * f_env_amt * 4.8 + (self.velocity - 0.5) * 1.0).clamp(-4.0, 5.5);
                let fc = (base_cut * 2.0_f32.powf(env_oct)).clamp(28.0, self.sr * 0.42);
                let filt = self.ladder.process(mix_in * 0.85, fc, res, slope, drive, self.sr);
                filt * a_env * (0.4 + 0.6 * self.velocity) * 0.72
            } else {
                0.0
            };

            // Subtle stereo width polish while keeping bass mono-focused
            let (cl, cr) = self.chorus.process(mono, mono, 0.38, 1.4, 0.14);
            let wl = self.dc_l.process(cl);
            let wr = self.dc_r.process(cr);
            out_l[s] = soft_limit(self.sat_l.process(wl * master * 1.15));
            out_r[s] = soft_limit(self.sat_r.process(wr * master * 1.15));
        }
    }
}

// ============================================================================
// 4. SympSupersaw98Engine — 7-Oscillator Supersaw + Feedback Osc Trance Poly
// ============================================================================

pub const SUPERSAW98_PARAM_COUNT: usize = 18;
pub const SUPERSAW98_PRESET_COUNT: usize = 12;

/// Classic asymmetric 7-saw detune ratios (1 center + 6 side saws).
const SUPERSAW_RATIOS: [f32; 7] = [
    -0.11002313,
    -0.06288439,
    -0.01952356,
    0.0,
    0.01991221,
    0.06216538,
    0.10745242,
];

pub const SUPERSAW98_PARAM_SPECS: [ParamSpec; SUPERSAW98_PARAM_COUNT] = [
    ParamSpec::new(0, "Osc1 Mode", "Osc", 0.0, 2.0, 0.0, "", true),
    ParamSpec::new(1, "Supersaw Detune", "Osc", 0.0, 1.0, 0.58, "", false),
    ParamSpec::new(2, "Supersaw Mix", "Osc", 0.0, 1.0, 0.75, "", false),
    ParamSpec::new(3, "Feedback Grit", "Osc", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(4, "Osc2 Semi", "Osc", -24.0, 24.0, 0.0, "st", false),
    ParamSpec::new(5, "Osc Balance", "Osc", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(6, "Cross-Mod", "Mod", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(7, "Filter Cutoff", "Filter", 40.0, 16000.0, 2800.0, "Hz", false),
    ParamSpec::new(8, "Filter Res", "Filter", 0.0, 0.94, 0.26, "", false),
    ParamSpec::new(9, "Filter Slope", "Filter", 0.0, 1.0, 1.0, "", true),
    ParamSpec::new(10, "Filter Env Amt", "Filter", -1.0, 1.0, 0.55, "", false),
    ParamSpec::new(11, "Filter Decay", "Env", 0.02, 3.0, 0.48, "s", false),
    ParamSpec::new(12, "Amp Attack", "Env", 0.001, 2.0, 0.008, "s", false),
    ParamSpec::new(13, "Amp Release", "Env", 0.02, 4.0, 0.55, "s", false),
    ParamSpec::new(14, "Chorus Mix", "FX", 0.0, 1.0, 0.40, "", false),
    ParamSpec::new(15, "Delay Mix", "FX", 0.0, 1.0, 0.38, "", false),
    ParamSpec::new(16, "Delay Feedback", "FX", 0.0, 0.85, 0.45, "", false),
    ParamSpec::new(17, "Master Gain", "Out", 0.0, 1.0, 0.82, "", false),
];

#[derive(Debug, Clone, Copy)]
pub struct Supersaw98Preset {
    pub name: &'static str,
    pub category: &'static str,
    pub values: [f32; SUPERSAW98_PARAM_COUNT],
}

pub const SUPERSAW98_PRESETS: [Supersaw98Preset; SUPERSAW98_PRESET_COUNT] = [
    Supersaw98Preset {
        name: "Euphoric Trance Anthem",
        category: "Lead",
        values: [0.0, 0.65, 0.82, 0.0, 0.0, 0.18, 0.0, 3200.0, 0.24, 1.0, 0.60, 0.42, 0.005, 0.55, 0.45, 0.42, 0.52, 0.82],
    },
    Supersaw98Preset {
        name: "Feedback Grit Lead",
        category: "Lead",
        values: [1.0, 0.25, 0.50, 0.78, 0.0, 0.30, 0.15, 2600.0, 0.42, 1.0, 0.58, 0.38, 0.006, 0.45, 0.32, 0.38, 0.45, 0.82],
    },
    Supersaw98Preset {
        name: "Classic 98 Rave Chord",
        category: "Stab",
        values: [0.0, 0.78, 0.90, 0.0, 12.0, 0.28, 0.0, 2100.0, 0.30, 0.0, 0.72, 0.28, 0.002, 0.35, 0.50, 0.44, 0.48, 0.82],
    },
    Supersaw98Preset {
        name: "Wide Detuned Pluck",
        category: "Pluck",
        values: [0.0, 0.58, 0.78, 0.0, 12.0, 0.22, 0.0, 950.0, 0.34, 1.0, 0.82, 0.24, 0.002, 0.40, 0.48, 0.48, 0.55, 0.84],
    },
    Supersaw98Preset {
        name: "Cross-Mod Cyber Brass",
        category: "Brass",
        values: [2.0, 0.42, 0.65, 0.20, 7.0, 0.45, 0.52, 1800.0, 0.38, 1.0, 0.65, 0.55, 0.04, 0.65, 0.38, 0.32, 0.38, 0.82],
    },
    Supersaw98Preset {
        name: "Silky Supersaw Pad",
        category: "Pad",
        values: [0.0, 0.52, 0.85, 0.0, 0.0, 0.15, 0.0, 1600.0, 0.20, 0.0, 0.45, 1.20, 0.48, 1.80, 0.62, 0.46, 0.54, 0.80],
    },
    Supersaw98Preset {
        name: "Acid Feedback Bass",
        category: "Bass",
        values: [1.0, 0.15, 0.40, 0.86, -12.0, 0.38, 0.12, 680.0, 0.64, 1.0, 0.76, 0.26, 0.002, 0.22, 0.18, 0.20, 0.30, 0.84],
    },
    Supersaw98Preset {
        name: "Festival Gate Stabs",
        category: "Stab",
        values: [0.0, 0.72, 0.88, 0.0, 0.0, 0.24, 0.05, 1400.0, 0.32, 1.0, 0.78, 0.18, 0.002, 0.20, 0.42, 0.50, 0.58, 0.82],
    },
    Supersaw98Preset {
        name: "Shimmering Arp Saw",
        category: "Pluck",
        values: [0.0, 0.48, 0.72, 0.0, 12.0, 0.32, 0.0, 1900.0, 0.28, 0.0, 0.66, 0.22, 0.002, 0.32, 0.46, 0.52, 0.56, 0.82],
    },
    Supersaw98Preset {
        name: "Metallic Ring Pluck",
        category: "Keys",
        values: [1.0, 0.30, 0.55, 0.68, 7.0, 0.48, 0.62, 2400.0, 0.44, 0.0, 0.60, 0.32, 0.003, 0.48, 0.36, 0.42, 0.46, 0.80],
    },
    Supersaw98Preset {
        name: "Midnight Euro Pad",
        category: "Pad",
        values: [0.0, 0.60, 0.80, 0.0, -12.0, 0.30, 0.0, 1250.0, 0.24, 1.0, 0.50, 1.10, 0.38, 1.60, 0.58, 0.44, 0.50, 0.80],
    },
    Supersaw98Preset {
        name: "Detuned Unison Lead",
        category: "Lead",
        values: [0.0, 0.88, 0.94, 0.0, 0.0, 0.20, 0.08, 3800.0, 0.30, 1.0, 0.52, 0.38, 0.004, 0.48, 0.44, 0.40, 0.48, 0.82],
    },
];

#[derive(Clone)]
struct Supersaw98Voice {
    active: bool,
    note: u8,
    velocity: f32,
    age: u64,
    saws: [BlepOsc; 7],
    osc2: BlepOsc,
    fb_buf: [f32; FB_OSC_BUF_LEN],
    fb_idx: usize,
    fb_lp: f32,
    svf: CytomicSvf,
    amp_env: DahdsrEnv,
    flt_env: DahdsrEnv,
    pan_l: f32,
    pan_r: f32,
}

impl Supersaw98Voice {
    fn new() -> Self {
        Self {
            active: false,
            note: 60,
            velocity: 0.8,
            age: 0,
            saws: [BlepOsc::new(); 7],
            osc2: BlepOsc::new(),
            fb_buf: [0.0; FB_OSC_BUF_LEN],
            fb_idx: 0,
            fb_lp: 0.0,
            svf: CytomicSvf::new(),
            amp_env: DahdsrEnv::new(),
            flt_env: DahdsrEnv::new(),
            pan_l: 0.707,
            pan_r: 0.707,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        for o in &mut self.saws {
            o.reset(0.0);
        }
        self.osc2.reset(0.0);
        self.fb_buf.fill(0.0);
        self.fb_idx = 0;
        self.fb_lp = 0.0;
        self.svf.clear();
        self.amp_env.reset();
        self.flt_env.reset();
    }
}

#[derive(Clone)]
pub struct SympSupersaw98Engine {
    sr: f32,
    params: [f32; SUPERSAW98_PARAM_COUNT],
    cutoff_smooth: Smoother,
    gain_smooth: Smoother,
    voices: [Supersaw98Voice; POLY_VOICES],
    age_counter: u64,
    pitch_bend_semi: f32,
    rng: DetRng,
    chorus: StereoChorus,
    delay: Box<StereoDiffusionDelay>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
}

impl SympSupersaw98Engine {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut e = Self {
            sr,
            params: SUPERSAW98_PRESETS[0].values,
            cutoff_smooth: Smoother::new(SUPERSAW98_PRESETS[0].values[7], 7.0, sr),
            gain_smooth: Smoother::new(SUPERSAW98_PRESETS[0].values[17], 5.0, sr),
            voices: core::array::from_fn(|_| Supersaw98Voice::new()),
            age_counter: 0,
            pitch_bend_semi: 0.0,
            rng: DetRng::new(0x1998_0004_57A1_0004),
            chorus: StereoChorus::new(sr),
            delay: Box::new(StereoDiffusionDelay::new(sr)),
            dc_l: SrDcBlocker::new(sr, 15.0),
            dc_r: SrDcBlocker::new(sr, 15.0),
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
        };
        e.load_preset(0);
        e
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let mut active = [false; POLY_VOICES];
        let mut envs = [0.0; POLY_VOICES];
        let mut ages = [0u64; POLY_VOICES];
        for i in 0..POLY_VOICES {
            active[i] = self.voices[i].active;
            envs[i] = self.voices[i].amp_env.level;
            ages[i] = self.voices[i].age;
        }
        let idx = alloc_poly_voice(&active, &envs, &ages);
        self.age_counter += 1;
        let pan_pos = ((idx as f32 / (POLY_VOICES - 1) as f32) - 0.5) * 0.6;
        let angle = (pan_pos + 0.5) * (PI * 0.5);

        let v = &mut self.voices[idx];
        v.active = true;
        v.note = note;
        v.velocity = velocity.clamp(0.05, 1.0);
        v.age = self.age_counter;
        for o in &mut v.saws {
            o.reset(self.rng.next_bipolar() * 0.5 + 0.5);
        }
        v.osc2.reset(self.rng.next_bipolar() * 0.5 + 0.5);
        v.fb_buf.fill(0.0);
        v.fb_lp = 0.0;
        v.amp_env.trigger(0.0);
        v.flt_env.trigger(0.0);
        v.pan_l = angle.cos();
        v.pan_r = angle.sin();
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.amp_env.release();
                v.flt_env.release();
            }
        }
    }
}

impl SympInstrument for SympSupersaw98Engine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.supersaw98"
    }
    fn display_name(&self) -> &'static str {
        "SYMP SwarmSaw"
    }
    fn category(&self) -> &'static str {
        "Digital Poly"
    }
    fn param_specs(&self) -> &'static [ParamSpec] {
        &SUPERSAW98_PARAM_SPECS
    }
    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < SUPERSAW98_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }
    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < SUPERSAW98_PARAM_COUNT {
            let c = SUPERSAW98_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = c;
            if idx == 7 {
                self.cutoff_smooth.set_target(c);
            } else if idx == 17 {
                self.gain_smooth.set_target(c);
            }
        }
    }
    fn preset_count(&self) -> usize {
        SUPERSAW98_PRESET_COUNT
    }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let i = index.min(SUPERSAW98_PRESET_COUNT - 1);
        PresetMeta {
            index: i,
            name: SUPERSAW98_PRESETS[i].name,
            category: SUPERSAW98_PRESETS[i].category,
            author: "SYMP",
        }
    }
    fn load_preset(&mut self, index: usize) {
        let i = index.min(SUPERSAW98_PRESET_COUNT - 1);
        self.params = SUPERSAW98_PRESETS[i].values;
        self.cutoff_smooth.reset(self.params[7]);
        self.gain_smooth.reset(self.params[17]);
    }
    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.cutoff_smooth.set_time_ms(7.0, self.sr);
        self.gain_smooth.set_time_ms(5.0, self.sr);
        self.chorus.set_sample_rate(self.sr);
        self.delay.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 15.0);
        self.dc_r.set_sample_rate(self.sr, 15.0);
    }
    fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.age_counter = 0;
        self.pitch_bend_semi = 0.0;
        self.rng = DetRng::new(0x1998_0004_57A1_0004);
        self.chorus.clear();
        self.delay.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.sat_l.clear();
        self.sat_r.clear();
        self.cutoff_smooth.reset(self.params[7]);
        self.gain_smooth.reset(self.params[17]);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        let osc1_mode = self.params[0] as u8;
        let detune = self.params[1];
        let ss_mix = self.params[2];
        let fb_grit = self.params[3];
        let semi2 = self.params[4];
        let osc_bal = self.params[5];
        let xmod = self.params[6];
        let res = self.params[8];
        let slope_mode = if self.params[9] >= 0.5 { SvfMode::Lp24 } else { SvfMode::Lp12 };
        let f_env_amt = self.params[10];
        let f_dec = self.params[11];
        let amp_att = self.params[12];
        let amp_rel = self.params[13];
        let chorus_mix = self.params[14];
        let delay_mix = self.params[15];
        let delay_fb = self.params[16];

        // Non-linear supersaw detune curve (gives subtle spread low, lush trance spread high)
        let det_curve = detune * detune * 0.85 + detune * 0.15;
        let side_gain = ss_mix * 0.24;
        let center_gain = 0.65 - 0.22 * ss_mix;
        let q = 0.707 + res * 8.5;

        for s in 0..n {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= s {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => {
                        if velocity > 0.0 {
                            self.note_on(note, velocity);
                        } else {
                            self.note_off(note);
                        }
                    }
                    SympEventKind::NoteOff { note } => self.note_off(note),
                    SympEventKind::PitchBend { semitones } => self.pitch_bend_semi = semitones,
                    _ => {}
                }
                ev_idx += 1;
            }

            let base_cut = self.cutoff_smooth.next();
            let master = self.gain_smooth.next();

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                let a_env = v.amp_env.next(amp_att, 0.0, 0.45, 0.80, amp_rel, false, self.sr);
                if !v.amp_env.is_active() {
                    v.active = false;
                    continue;
                }
                let f_env = v.flt_env.next(
                    (amp_att * 0.6).max(0.002),
                    0.0,
                    f_dec,
                    0.28,
                    amp_rel * 0.85,
                    false,
                    self.sr,
                );

                let f_base = midi_note_to_hz(v.note as f32 + self.pitch_bend_semi);
                let f2 = f_base * semitones_ratio(semi2);
                let o2 = v.osc2.next_saw(f2, self.sr);
                let f1 = (f_base * (1.0 + xmod * 1.35 * o2)).clamp(20.0, self.sr * 0.44);

                let o1 = match osc1_mode {
                    0 => {
                        // 7-oscillator detuned Supersaw
                        let mut acc = v.saws[3].next_saw(f1, self.sr) * center_gain;
                        for k in 0..7 {
                            if k == 3 {
                                continue;
                            }
                            let fk = (f1 * (1.0 + SUPERSAW_RATIOS[k] * det_curve))
                                .clamp(20.0, self.sr * 0.44);
                            acc += v.saws[k].next_saw(fk, self.sr) * side_gain;
                        }
                        acc
                    }
                    1 => {
                        // Feedback Oscillator: saw fed through a 1-cycle pitched comb feedback delay
                        let saw = v.saws[3].next_saw(f1, self.sr);
                        let period = (self.sr / f1.max(35.0)).clamp(4.0, (FB_OSC_BUF_LEN - 4) as f32);
                        let fl = period.floor();
                        let i0 = v.fb_idx.wrapping_sub(fl as usize) & FB_OSC_BUF_MASK;
                        let i1 = v.fb_idx.wrapping_sub(fl as usize + 1) & FB_OSC_BUF_MASK;
                        let delayed = v.fb_buf[i0] + (period - fl) * (v.fb_buf[i1] - v.fb_buf[i0]);
                        v.fb_lp = 0.65 * delayed + 0.35 * v.fb_lp;
                        let fb_sig = fast_tanh_pade(saw * 0.72 + v.fb_lp * (0.25 + 0.68 * fb_grit));
                        v.fb_buf[v.fb_idx] = fb_sig;
                        v.fb_idx = (v.fb_idx + 1) & FB_OSC_BUF_MASK;
                        fb_sig
                    }
                    _ => {
                        // Dual detuned saw with harmonic bite
                        let sa = v.saws[2].next_saw(f1 * (1.0 - 0.015 * det_curve), self.sr);
                        let sb = v.saws[4].next_saw(f1 * (1.0 + 0.015 * det_curve), self.sr);
                        0.55 * (sa + sb)
                    }
                };

                let mixed = o1 * (1.0 - osc_bal) + o2 * osc_bal;
                let env_oct = (f_env * f_env_amt * 4.5 + (v.velocity - 0.5) * 1.1).clamp(-4.0, 5.5);
                let fc = (base_cut * 2.0_f32.powf(env_oct)).clamp(35.0, self.sr * 0.42);
                let filt = v.svf.process(mixed, fc, q, slope_mode, self.sr);

                let amp = a_env * (0.35 + 0.65 * v.velocity) * 0.28;
                sum_l += filt * amp * v.pan_l;
                sum_r += filt * amp * v.pan_r;
            }

            let (cl, cr) = self.chorus.process(sum_l, sum_r, 0.62, 3.0, chorus_mix);
            let (dl, dr) = self.delay.process(cl, cr, 145.0, 218.0, delay_fb, 0.25, true, delay_mix * 0.7);
            let wl = self.dc_l.process(dl);
            let wr = self.dc_r.process(dr);
            out_l[s] = soft_limit(self.sat_l.process(wl * master * 1.15));
            out_r[s] = soft_limit(self.sat_r.process(wr * master * 1.15));
        }
    }
}

// ============================================================================
// 5. SympBinauralGEngine — True Binaural Dual-Channel Hybrid Polysynth
// ============================================================================

pub const BINAURAL_G_PARAM_COUNT: usize = 18;
pub const BINAURAL_G_PRESET_COUNT: usize = 12;

pub const BINAURAL_G_PARAM_SPECS: [ParamSpec; BINAURAL_G_PARAM_COUNT] = [
    ParamSpec::new(0, "DDS1 Wave Morph", "DDS", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(1, "DDS2 Wave", "DDS", 0.0, 3.0, 1.0, "", true),
    ParamSpec::new(2, "DDS2 Semi", "DDS", -24.0, 24.0, 0.0, "st", false),
    ParamSpec::new(3, "Osc Mix", "DDS", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(4, "Binaural Phase", "Binaural", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(5, "Binaural Spread", "Binaural", 0.0, 1.0, 0.72, "", false),
    ParamSpec::new(6, "Layer Blend", "Layer", 0.0, 1.0, 0.38, "", false),
    ParamSpec::new(7, "Cross-Mod", "Mod", 0.0, 1.0, 0.08, "", false),
    ParamSpec::new(8, "Filter Cutoff", "Filter", 40.0, 16000.0, 2400.0, "Hz", false),
    ParamSpec::new(9, "Filter Res", "Filter", 0.0, 0.94, 0.26, "", false),
    ParamSpec::new(10, "Filter Env Amt", "Filter", -1.0, 1.0, 0.48, "", false),
    ParamSpec::new(11, "Binaural LFO Rate", "Mod", 0.05, 12.0, 0.65, "Hz", false),
    ParamSpec::new(12, "Binaural LFO Depth", "Mod", 0.0, 1.0, 0.32, "", false),
    ParamSpec::new(13, "Amp Attack", "Env", 0.002, 3.0, 0.18, "s", false),
    ParamSpec::new(14, "Amp Release", "Env", 0.02, 6.0, 1.50, "s", false),
    ParamSpec::new(15, "Chorus Mix", "FX", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(16, "Reverb Mix", "FX", 0.0, 1.0, 0.48, "", false),
    ParamSpec::new(17, "Master Gain", "Out", 0.0, 1.0, 0.80, "", false),
];

#[derive(Debug, Clone, Copy)]
pub struct BinauralGPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub values: [f32; BINAURAL_G_PARAM_COUNT],
}

pub const BINAURAL_G_PRESETS: [BinauralGPreset; BINAURAL_G_PRESET_COUNT] = [
    BinauralGPreset {
        name: "True Binaural Horizon",
        category: "Pad",
        values: [0.52, 1.0, 0.0, 0.46, 0.40, 0.82, 0.45, 0.06, 2200.0, 0.26, 0.50, 0.48, 0.38, 0.35, 2.0, 0.46, 0.54, 0.80],
    },
    BinauralGPreset {
        name: "Dual-Channel Glass Pad",
        category: "Pad",
        values: [0.74, 0.0, 12.0, 0.42, 0.50, 0.88, 0.55, 0.14, 3400.0, 0.32, 0.42, 0.36, 0.44, 0.45, 2.4, 0.50, 0.60, 0.78],
    },
    BinauralGPreset {
        name: "Phase-Shifted Poly Keys",
        category: "Keys",
        values: [0.28, 2.0, 0.0, 0.40, 0.32, 0.65, 0.30, 0.08, 2800.0, 0.22, 0.56, 1.10, 0.26, 0.008, 1.0, 0.38, 0.42, 0.82],
    },
    BinauralGPreset {
        name: "Hybrid Wave Morph Swell",
        category: "Pad",
        values: [0.68, 1.0, 7.0, 0.50, 0.45, 0.85, 0.52, 0.12, 1500.0, 0.35, 0.60, 0.28, 0.52, 0.65, 2.6, 0.48, 0.58, 0.80],
    },
    BinauralGPreset {
        name: "Quadrature LFO Strings",
        category: "Strings",
        values: [0.48, 1.0, 0.0, 0.52, 0.38, 0.80, 0.40, 0.0, 2600.0, 0.20, 0.36, 0.72, 0.42, 0.42, 1.9, 0.56, 0.50, 0.80],
    },
    BinauralGPreset {
        name: "Wide Stereo Pluck Bells",
        category: "Pluck",
        values: [0.78, 0.0, 12.0, 0.45, 0.48, 0.78, 0.48, 0.24, 1800.0, 0.38, 0.72, 1.60, 0.22, 0.004, 1.2, 0.36, 0.52, 0.80],
    },
    BinauralGPreset {
        name: "Deep Space Binaural Drone",
        category: "Drone",
        values: [0.62, 3.0, -12.0, 0.55, 0.50, 0.92, 0.58, 0.18, 920.0, 0.44, 0.46, 0.18, 0.56, 0.95, 3.5, 0.52, 0.68, 0.80],
    },
    BinauralGPreset {
        name: "Harmonic Layer Brass",
        category: "Brass",
        values: [0.50, 1.0, 0.0, 0.48, 0.28, 0.68, 0.44, 0.04, 1450.0, 0.30, 0.66, 0.55, 0.24, 0.12, 1.1, 0.40, 0.44, 0.82],
    },
    BinauralGPreset {
        name: "Liquid Digital Choir",
        category: "Pad",
        values: [0.85, 0.0, 7.0, 0.42, 0.44, 0.84, 0.60, 0.10, 2100.0, 0.48, 0.40, 0.42, 0.48, 0.55, 2.2, 0.58, 0.62, 0.78],
    },
    BinauralGPreset {
        name: "Cross-Mod Stereo Lead",
        category: "Lead",
        values: [0.56, 2.0, 0.0, 0.46, 0.26, 0.62, 0.32, 0.42, 2900.0, 0.36, 0.58, 2.40, 0.28, 0.012, 0.75, 0.34, 0.40, 0.82],
    },
    BinauralGPreset {
        name: "Velvet Twin-Filter Pad",
        category: "Pad",
        values: [0.38, 3.0, -12.0, 0.50, 0.42, 0.86, 0.46, 0.05, 1350.0, 0.28, 0.44, 0.32, 0.40, 0.60, 2.5, 0.54, 0.56, 0.80],
    },
    BinauralGPreset {
        name: "Crystalline Aurora Keys",
        category: "Keys",
        values: [0.72, 0.0, 12.0, 0.44, 0.36, 0.76, 0.54, 0.16, 3600.0, 0.26, 0.52, 0.88, 0.32, 0.010, 1.4, 0.44, 0.54, 0.80],
    },
];

#[derive(Clone, Copy)]
struct BinauralGVoice {
    active: bool,
    note: u8,
    velocity: f32,
    age: u64,
    dds1_l: BlepOsc,
    dds1_r: BlepOsc,
    dds2_l: BlepOsc,
    dds2_r: BlepOsc,
    layer_l: BlepOsc,
    layer_r: BlepOsc,
    flt_l: Ladder4Pole,
    flt_r: Ladder4Pole,
    amp_env: DahdsrEnv,
    flt_env: DahdsrEnv,
    lfo_phase: f32,
}

impl BinauralGVoice {
    const fn new() -> Self {
        Self {
            active: false,
            note: 60,
            velocity: 0.8,
            age: 0,
            dds1_l: BlepOsc::new(),
            dds1_r: BlepOsc::new(),
            dds2_l: BlepOsc::new(),
            dds2_r: BlepOsc::new(),
            layer_l: BlepOsc::new(),
            layer_r: BlepOsc::new(),
            flt_l: Ladder4Pole::new(),
            flt_r: Ladder4Pole::new(),
            amp_env: DahdsrEnv::new(),
            flt_env: DahdsrEnv::new(),
            lfo_phase: 0.0,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.dds1_l.reset(0.0);
        self.dds1_r.reset(0.0);
        self.dds2_l.reset(0.0);
        self.dds2_r.reset(0.0);
        self.layer_l.reset(0.0);
        self.layer_r.reset(0.0);
        self.flt_l.clear();
        self.flt_r.clear();
        self.amp_env.reset();
        self.flt_env.reset();
        self.lfo_phase = 0.0;
    }
}

#[derive(Clone)]
pub struct SympBinauralGEngine {
    sr: f32,
    params: [f32; BINAURAL_G_PARAM_COUNT],
    cutoff_smooth: Smoother,
    gain_smooth: Smoother,
    voices: [BinauralGVoice; POLY_VOICES],
    age_counter: u64,
    pitch_bend_semi: f32,
    rng: DetRng,
    chorus: StereoChorus,
    reverb: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
}

impl SympBinauralGEngine {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut e = Self {
            sr,
            params: BINAURAL_G_PRESETS[0].values,
            cutoff_smooth: Smoother::new(BINAURAL_G_PRESETS[0].values[8], 8.0, sr),
            gain_smooth: Smoother::new(BINAURAL_G_PRESETS[0].values[17], 6.0, sr),
            voices: [BinauralGVoice::new(); POLY_VOICES],
            age_counter: 0,
            pitch_bend_semi: 0.0,
            rng: DetRng::new(0xB1A9_0005_57A1_0005),
            chorus: StereoChorus::new(sr),
            reverb: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 15.0),
            dc_r: SrDcBlocker::new(sr, 15.0),
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
        };
        e.load_preset(0);
        e
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let mut active = [false; POLY_VOICES];
        let mut envs = [0.0; POLY_VOICES];
        let mut ages = [0u64; POLY_VOICES];
        for i in 0..POLY_VOICES {
            active[i] = self.voices[i].active;
            envs[i] = self.voices[i].amp_env.level;
            ages[i] = self.voices[i].age;
        }
        let idx = alloc_poly_voice(&active, &envs, &ages);
        self.age_counter += 1;

        let p0 = self.rng.next_bipolar() * 0.25 + 0.5;
        let phase_off = self.params[4] * 0.5;
        let v = &mut self.voices[idx];
        v.active = true;
        v.note = note;
        v.velocity = velocity.clamp(0.05, 1.0);
        v.age = self.age_counter;
        v.dds1_l.reset(p0);
        v.dds1_r.reset(p0 + phase_off);
        v.dds2_l.reset(p0);
        v.dds2_r.reset(p0 + phase_off * 0.75);
        v.layer_l.reset(p0 * 0.5);
        v.layer_r.reset(p0 * 0.5 + phase_off);
        v.lfo_phase = (idx as f32) * 0.125;
        v.amp_env.trigger(0.0);
        v.flt_env.trigger(0.0);
    }

    fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.amp_env.release();
                v.flt_env.release();
            }
        }
    }
}

impl SympInstrument for SympBinauralGEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.binaural_g"
    }
    fn display_name(&self) -> &'static str {
        "SYMP Binaura"
    }
    fn category(&self) -> &'static str {
        "Hybrid Poly"
    }
    fn param_specs(&self) -> &'static [ParamSpec] {
        &BINAURAL_G_PARAM_SPECS
    }
    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < BINAURAL_G_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }
    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < BINAURAL_G_PARAM_COUNT {
            let c = BINAURAL_G_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = c;
            if idx == 8 {
                self.cutoff_smooth.set_target(c);
            } else if idx == 17 {
                self.gain_smooth.set_target(c);
            }
        }
    }
    fn preset_count(&self) -> usize {
        BINAURAL_G_PRESET_COUNT
    }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let i = index.min(BINAURAL_G_PRESET_COUNT - 1);
        PresetMeta {
            index: i,
            name: BINAURAL_G_PRESETS[i].name,
            category: BINAURAL_G_PRESETS[i].category,
            author: "SYMP",
        }
    }
    fn load_preset(&mut self, index: usize) {
        let i = index.min(BINAURAL_G_PRESET_COUNT - 1);
        self.params = BINAURAL_G_PRESETS[i].values;
        self.cutoff_smooth.reset(self.params[8]);
        self.gain_smooth.reset(self.params[17]);
    }
    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.cutoff_smooth.set_time_ms(8.0, self.sr);
        self.gain_smooth.set_time_ms(6.0, self.sr);
        self.chorus.set_sample_rate(self.sr);
        self.reverb.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 15.0);
        self.dc_r.set_sample_rate(self.sr, 15.0);
    }
    fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.age_counter = 0;
        self.pitch_bend_semi = 0.0;
        self.rng = DetRng::new(0xB1A9_0005_57A1_0005);
        self.chorus.clear();
        self.reverb.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.sat_l.clear();
        self.sat_r.clear();
        self.cutoff_smooth.reset(self.params[8]);
        self.gain_smooth.reset(self.params[17]);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        let morph = self.params[0];
        let dds2_wave = self.params[1] as u8;
        let dds2_semi = self.params[2];
        let osc_mix = self.params[3];
        let bin_phase = self.params[4];
        let bin_spread = self.params[5];
        let layer_blend = self.params[6];
        let xmod = self.params[7];
        let res = self.params[9];
        let f_env_amt = self.params[10];
        let lfo_rate = self.params[11];
        let lfo_depth = self.params[12];
        let amp_att = self.params[13];
        let amp_rel = self.params[14];
        let chorus_mix = self.params[15];
        let reverb_mix = self.params[16];

        let lr_detune_c = bin_spread * 14.0;

        for s in 0..n {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= s {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => {
                        if velocity > 0.0 {
                            self.note_on(note, velocity);
                        } else {
                            self.note_off(note);
                        }
                    }
                    SympEventKind::NoteOff { note } => self.note_off(note),
                    SympEventKind::PitchBend { semitones } => self.pitch_bend_semi = semitones,
                    _ => {}
                }
                ev_idx += 1;
            }

            let base_cut = self.cutoff_smooth.next();
            let master = self.gain_smooth.next();

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                let a_env = v.amp_env.next(amp_att, 0.0, 0.55, 0.82, amp_rel, false, self.sr);
                if !v.amp_env.is_active() {
                    v.active = false;
                    continue;
                }
                let f_env = v.flt_env.next(
                    (amp_att * 0.9).max(0.008),
                    0.0,
                    0.75,
                    0.42,
                    amp_rel * 0.9,
                    false,
                    self.sr,
                );

                // Quadrature Binaural LFO: Left uses sin(phase), Right uses sin(phase + bin_phase * pi)
                v.lfo_phase += lfo_rate / self.sr;
                if v.lfo_phase >= 1.0 {
                    v.lfo_phase -= 1.0;
                }
                let lfo_l = (v.lfo_phase * TAU).sin();
                let lfo_r = ((v.lfo_phase + 0.5 * bin_phase) * TAU).sin();

                let f_base = midi_note_to_hz(v.note as f32 + self.pitch_bend_semi);
                let f2_l = f_base * semitones_ratio(dds2_semi) * cents_ratio(-lr_detune_c * 0.5);
                let f2_r = f_base * semitones_ratio(dds2_semi) * cents_ratio(lr_detune_c * 0.5);

                let d2_l = match dds2_wave {
                    0 => v.dds2_l.next_sine(f2_l, self.sr),
                    1 => v.dds2_l.next_saw(f2_l, self.sr),
                    2 => v.dds2_l.next_pulse(f2_l, self.sr, 0.5),
                    _ => v.dds2_l.next_tri(f2_l, self.sr),
                };
                let d2_r = match dds2_wave {
                    0 => v.dds2_r.next_sine(f2_r, self.sr),
                    1 => v.dds2_r.next_saw(f2_r, self.sr),
                    2 => v.dds2_r.next_pulse(f2_r, self.sr, 0.5),
                    _ => v.dds2_r.next_tri(f2_r, self.sr),
                };

                let f1_l = (f_base * cents_ratio(-lr_detune_c * 0.5) * (1.0 + xmod * 1.2 * d2_l))
                    .clamp(20.0, self.sr * 0.44);
                let f1_r = (f_base * cents_ratio(lr_detune_c * 0.5) * (1.0 + xmod * 1.2 * d2_r))
                    .clamp(20.0, self.sr * 0.44);

                let morph_l = (morph + lfo_l * lfo_depth * 0.25).clamp(0.0, 1.0);
                let morph_r = (morph + lfo_r * lfo_depth * 0.25).clamp(0.0, 1.0);

                let d1_l = v.dds1_l.next_dds_morph(f1_l, self.sr, morph_l, 0.0);
                let d1_r = v.dds1_r.next_dds_morph(f1_r, self.sr, morph_r, bin_phase * 0.5);

                // Dual-layer upper harmonic sheen (octave up, opposite stereo phase)
                let lay_l = v.layer_l.next_sine(f_base * 2.0 * cents_ratio(lr_detune_c * 0.35), self.sr);
                let lay_r = v.layer_r.next_sine(f_base * 2.0 * cents_ratio(-lr_detune_c * 0.35), self.sr);

                let in_l = d1_l * (1.0 - osc_mix) + d2_l * osc_mix + lay_l * layer_blend * 0.35;
                let in_r = d1_r * (1.0 - osc_mix) + d2_r * osc_mix + lay_r * layer_blend * 0.35;

                let env_oct = (f_env * f_env_amt * 4.0 + (v.velocity - 0.5) * 1.0).clamp(-4.0, 5.0);
                let cut_l = (base_cut * 2.0_f32.powf(env_oct + lfo_l * lfo_depth * 1.1))
                    .clamp(35.0, self.sr * 0.42);
                let cut_r = (base_cut * 2.0_f32.powf(env_oct + lfo_r * lfo_depth * 1.1))
                    .clamp(35.0, self.sr * 0.42);

                let fl = v.flt_l.process(in_l, cut_l, res, 3, 0.14, self.sr);
                let fr = v.flt_r.process(in_r, cut_r, res, 3, 0.14, self.sr);

                // Binaural stereo width matrix
                let mid = 0.5 * (fl + fr);
                let side = 0.5 * (fl - fr) * (0.25 + 0.95 * bin_spread);
                let amp = a_env * (0.35 + 0.65 * v.velocity) * 0.26;
                sum_l += (mid + side) * amp;
                sum_r += (mid - side) * amp;
            }

            let (cl, cr) = self.chorus.process(sum_l, sum_r, 0.48, 2.6, chorus_mix);
            let (rl, rr) = self.reverb.process(cl, cr, 0.74, 0.30);
            let wl = self.dc_l.process(cl * (1.0 - 0.35 * reverb_mix) + rl * reverb_mix * 0.85);
            let wr = self.dc_r.process(cr * (1.0 - 0.35 * reverb_mix) + rr * reverb_mix * 0.85);
            out_l[s] = soft_limit(self.sat_l.process(wl * master * 1.15));
            out_r[s] = soft_limit(self.sat_r.process(wr * master * 1.15));
        }
    }
}

// ============================================================================
// 6. SympAcid101Engine — Single-VCO + Sub + PWM + Self-Oscillating Acid Mono
// ============================================================================

pub const ACID101_PARAM_COUNT: usize = 18;
pub const ACID101_PRESET_COUNT: usize = 12;

pub const ACID101_PARAM_SPECS: [ParamSpec; ACID101_PARAM_COUNT] = [
    ParamSpec::new(0, "Saw Level", "VCO", 0.0, 1.0, 0.85, "", false),
    ParamSpec::new(1, "Pulse Level", "VCO", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(2, "Pulse Width", "VCO", 0.08, 0.92, 0.50, "", false),
    ParamSpec::new(3, "Sub Level", "VCO", 0.0, 1.0, 0.55, "", false),
    ParamSpec::new(4, "Sub Mode", "VCO", 0.0, 2.0, 0.0, "", true),
    ParamSpec::new(5, "Noise Level", "VCO", 0.0, 1.0, 0.02, "", false),
    ParamSpec::new(6, "Filter Cutoff", "VCF", 30.0, 16000.0, 480.0, "Hz", false),
    ParamSpec::new(7, "Filter Res", "VCF", 0.0, 0.99, 0.68, "", false),
    ParamSpec::new(8, "Filter Env Amt", "VCF", 0.0, 1.0, 0.78, "", false),
    ParamSpec::new(9, "Filter KeyTrack", "VCF", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(10, "Accent Amount", "Acid", 0.0, 1.0, 0.65, "", false),
    ParamSpec::new(11, "Slide Time", "Acid", 0.0, 0.5, 0.07, "s", false),
    ParamSpec::new(12, "Env Attack", "Env", 0.001, 1.5, 0.002, "s", false),
    ParamSpec::new(13, "Env Decay", "Env", 0.01, 3.0, 0.26, "s", false),
    ParamSpec::new(14, "Env Sustain", "Env", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(15, "LFO Rate", "Mod", 0.1, 20.0, 3.5, "Hz", false),
    ParamSpec::new(16, "LFO Filter/PWM", "Mod", 0.0, 1.0, 0.12, "", false),
    ParamSpec::new(17, "Master Gain", "Out", 0.0, 1.0, 0.84, "", false),
];

#[derive(Debug, Clone, Copy)]
pub struct Acid101Preset {
    pub name: &'static str,
    pub category: &'static str,
    pub values: [f32; ACID101_PARAM_COUNT],
}

pub const ACID101_PRESETS: [Acid101Preset; ACID101_PRESET_COUNT] = [
    Acid101Preset {
        name: "Classic Acid Squelch",
        category: "Acid",
        values: [0.90, 0.20, 0.50, 0.45, 0.0, 0.0, 360.0, 0.82, 0.86, 0.40, 0.78, 0.08, 0.001, 0.22, 0.15, 2.5, 0.08, 0.84],
    },
    Acid101Preset {
        name: "Sub-Octave House Bass",
        category: "Bass",
        values: [0.65, 0.55, 0.42, 0.85, 0.0, 0.02, 520.0, 0.36, 0.68, 0.35, 0.45, 0.03, 0.002, 0.28, 0.35, 1.2, 0.14, 0.86],
    },
    Acid101Preset {
        name: "Screaming Resonance Lead",
        category: "Lead",
        values: [0.85, 0.40, 0.35, 0.30, 0.0, 0.04, 1200.0, 0.88, 0.72, 0.75, 0.60, 0.09, 0.004, 0.42, 0.45, 5.2, 0.18, 0.82],
    },
    Acid101Preset {
        name: "Rubber Slide Sequence",
        category: "Acid",
        values: [0.40, 0.85, 0.24, 0.60, 1.0, 0.0, 420.0, 0.74, 0.82, 0.45, 0.72, 0.12, 0.001, 0.20, 0.18, 3.0, 0.10, 0.84],
    },
    Acid101Preset {
        name: "Hollow PWM Funk Bass",
        category: "Bass",
        values: [0.15, 0.95, 0.30, 0.65, 0.0, 0.02, 640.0, 0.44, 0.70, 0.30, 0.50, 0.04, 0.002, 0.26, 0.30, 2.1, 0.52, 0.84],
    },
    Acid101Preset {
        name: "Deep Electro Sub",
        category: "Bass",
        values: [0.35, 0.40, 0.50, 0.95, 1.0, 0.0, 280.0, 0.30, 0.58, 0.25, 0.35, 0.04, 0.002, 0.34, 0.40, 0.8, 0.06, 0.86],
    },
    Acid101Preset {
        name: "Acid Accent Pluck",
        category: "Pluck",
        values: [0.80, 0.45, 0.22, 0.35, 2.0, 0.03, 460.0, 0.68, 0.88, 0.50, 0.85, 0.05, 0.001, 0.18, 0.08, 4.0, 0.12, 0.84],
    },
    Acid101Preset {
        name: "Liquid Filter Sweep",
        category: "Lead",
        values: [0.75, 0.55, 0.38, 0.40, 0.0, 0.05, 780.0, 0.78, 0.62, 0.65, 0.55, 0.11, 0.015, 0.65, 0.50, 1.6, 0.45, 0.82],
    },
    Acid101Preset {
        name: "Punchy Synthwave Bass",
        category: "Bass",
        values: [0.92, 0.30, 0.48, 0.72, 0.0, 0.02, 580.0, 0.38, 0.74, 0.40, 0.48, 0.02, 0.001, 0.24, 0.32, 1.8, 0.10, 0.85],
    },
    Acid101Preset {
        name: "Self-Oscillating Zap",
        category: "FX",
        values: [0.30, 0.20, 0.50, 0.20, 2.0, 0.10, 240.0, 0.96, 0.94, 0.80, 0.80, 0.10, 0.001, 0.16, 0.05, 7.5, 0.22, 0.80],
    },
    Acid101Preset {
        name: "Gritty Techno Saw",
        category: "Acid",
        values: [1.0, 0.25, 0.18, 0.55, 2.0, 0.06, 490.0, 0.76, 0.80, 0.45, 0.82, 0.07, 0.001, 0.24, 0.22, 3.8, 0.16, 0.84],
    },
    Acid101Preset {
        name: "Silky Mono Portamento",
        category: "Lead",
        values: [0.60, 0.70, 0.40, 0.35, 0.0, 0.0, 1500.0, 0.42, 0.54, 0.60, 0.38, 0.22, 0.012, 0.52, 0.65, 4.6, 0.28, 0.84],
    },
];

#[derive(Clone)]
pub struct SympAcid101Engine {
    sr: f32,
    params: [f32; ACID101_PARAM_COUNT],
    cutoff_smooth: Smoother,
    gain_smooth: Smoother,
    held_notes: [u8; 8],
    held_count: usize,
    curr_note: f32,
    target_note: f32,
    velocity: f32,
    accent: f32,
    vco: BlepOsc,
    sub_osc: BlepOsc,
    ladder: Ladder4Pole,
    env: DahdsrEnv,
    lfo_phase: f32,
    pitch_bend_semi: f32,
    rng: DetRng,
    chorus: StereoChorus,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
}

impl SympAcid101Engine {
    pub fn new(sr: f32) -> Self {
        let sr = sr.max(8000.0);
        let mut e = Self {
            sr,
            params: ACID101_PRESETS[0].values,
            cutoff_smooth: Smoother::new(ACID101_PRESETS[0].values[6], 5.0, sr),
            gain_smooth: Smoother::new(ACID101_PRESETS[0].values[17], 5.0, sr),
            held_notes: [0; 8],
            held_count: 0,
            curr_note: 48.0,
            target_note: 48.0,
            velocity: 0.8,
            accent: 0.0,
            vco: BlepOsc::new(),
            sub_osc: BlepOsc::new(),
            ladder: Ladder4Pole::new(),
            env: DahdsrEnv::new(),
            lfo_phase: 0.0,
            pitch_bend_semi: 0.0,
            rng: DetRng::new(0xA101_0006_57A1_0006),
            chorus: StereoChorus::new(sr),
            dc_l: SrDcBlocker::new(sr, 15.0),
            dc_r: SrDcBlocker::new(sr, 15.0),
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
        };
        e.load_preset(0);
        e
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let legato = self.held_count > 0;
        if self.held_count < self.held_notes.len() {
            self.held_notes[self.held_count] = note;
            self.held_count += 1;
        } else {
            self.held_notes[self.held_notes.len() - 1] = note;
        }
        self.velocity = velocity.clamp(0.05, 1.0);
        self.accent = if self.velocity > 0.78 {
            ((self.velocity - 0.78) / 0.22).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.target_note = note as f32;
        if !legato {
            self.curr_note = self.target_note;
            self.env.trigger(0.0);
        }
    }

    fn note_off(&mut self, note: u8) {
        let mut w = 0usize;
        for r in 0..self.held_count {
            if self.held_notes[r] != note {
                self.held_notes[w] = self.held_notes[r];
                w += 1;
            }
        }
        self.held_count = w;
        if self.held_count == 0 {
            self.env.release();
        } else {
            self.target_note = self.held_notes[self.held_count - 1] as f32;
        }
    }
}

impl SympInstrument for SympAcid101Engine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.acid101"
    }
    fn display_name(&self) -> &'static str {
        "SYMP Acidic"
    }
    fn category(&self) -> &'static str {
        "Analog Mono"
    }
    fn param_specs(&self) -> &'static [ParamSpec] {
        &ACID101_PARAM_SPECS
    }
    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < ACID101_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }
    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < ACID101_PARAM_COUNT {
            let c = ACID101_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = c;
            if idx == 6 {
                self.cutoff_smooth.set_target(c);
            } else if idx == 17 {
                self.gain_smooth.set_target(c);
            }
        }
    }
    fn preset_count(&self) -> usize {
        ACID101_PRESET_COUNT
    }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let i = index.min(ACID101_PRESET_COUNT - 1);
        PresetMeta {
            index: i,
            name: ACID101_PRESETS[i].name,
            category: ACID101_PRESETS[i].category,
            author: "SYMP",
        }
    }
    fn load_preset(&mut self, index: usize) {
        let i = index.min(ACID101_PRESET_COUNT - 1);
        self.params = ACID101_PRESETS[i].values;
        self.cutoff_smooth.reset(self.params[6]);
        self.gain_smooth.reset(self.params[17]);
    }
    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.cutoff_smooth.set_time_ms(5.0, self.sr);
        self.gain_smooth.set_time_ms(5.0, self.sr);
        self.chorus.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 15.0);
        self.dc_r.set_sample_rate(self.sr, 15.0);
    }
    fn reset(&mut self) {
        self.held_count = 0;
        self.curr_note = 48.0;
        self.target_note = 48.0;
        self.accent = 0.0;
        self.vco.reset(0.0);
        self.sub_osc.reset(0.0);
        self.ladder.clear();
        self.env.reset();
        self.lfo_phase = 0.0;
        self.pitch_bend_semi = 0.0;
        self.rng = DetRng::new(0xA101_0006_57A1_0006);
        self.chorus.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.sat_l.clear();
        self.sat_r.clear();
        self.cutoff_smooth.reset(self.params[6]);
        self.gain_smooth.reset(self.params[17]);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        let saw_lvl = self.params[0];
        let pulse_lvl = self.params[1];
        let pw_base = self.params[2];
        let sub_lvl = self.params[3];
        let sub_mode = self.params[4] as u8;
        let noise_lvl = self.params[5];
        let res = self.params[7];
        let f_env_amt = self.params[8];
        let key_trk = self.params[9];
        let accent_amt = self.params[10];
        let slide_s = self.params[11];
        let att = self.params[12];
        let dec = self.params[13];
        let sus = self.params[14];
        let lfo_rate = self.params[15];
        let lfo_mod = self.params[16];

        let slide_c = if slide_s > 0.002 {
            exp_coeff(slide_s * 0.25, self.sr)
        } else {
            1.0
        };

        for s in 0..n {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= s {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => {
                        if velocity > 0.0 {
                            self.note_on(note, velocity);
                        } else {
                            self.note_off(note);
                        }
                    }
                    SympEventKind::NoteOff { note } => self.note_off(note),
                    SympEventKind::PitchBend { semitones } => self.pitch_bend_semi = semitones,
                    _ => {}
                }
                ev_idx += 1;
            }

            let base_cut = self.cutoff_smooth.next();
            let master = self.gain_smooth.next();

            self.lfo_phase += lfo_rate / self.sr;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }
            let lfo = (self.lfo_phase * TAU).sin();

            let eff_dec = dec * (1.0 - 0.32 * self.accent * accent_amt);
            let env_val = self.env.next(att, 0.0, eff_dec, sus, 0.10, false, self.sr);

            let mono = if self.env.is_active() {
                self.curr_note += slide_c * (self.target_note - self.curr_note);
                let f = midi_note_to_hz(self.curr_note + self.pitch_bend_semi);
                let (p, dt, _) = self.vco.advance(f, self.sr);
                let saw = BlepOsc::eval_saw(p, dt) * saw_lvl;
                let pw = (pw_base + lfo * lfo_mod * 0.32).clamp(0.06, 0.94);
                let pulse = BlepOsc::eval_pulse(p, dt, pw) * pulse_lvl;
                let sub = match sub_mode {
                    0 => self.sub_osc.next_pulse(f * 0.5, self.sr, 0.5),
                    1 => self.sub_osc.next_pulse(f * 0.25, self.sr, 0.5),
                    _ => self.sub_osc.next_pulse(f * 0.25, self.sr, 0.25),
                } * sub_lvl;
                let noise = self.rng.next_bipolar() * noise_lvl;

                let vco_mix = (saw + pulse + sub * 0.7 + noise) * 0.55;
                let kt_oct = ((self.curr_note - 48.0) / 12.0) * key_trk;
                let acc_boost = self.accent * accent_amt;
                let env_oct = (env_val * (f_env_amt + 0.45 * acc_boost) * 5.2
                    + lfo * lfo_mod * 1.4
                    + kt_oct)
                    .clamp(-3.0, 6.0);
                let fc = (base_cut * 2.0_f32.powf(env_oct)).clamp(28.0, self.sr * 0.42);
                let filt = self.ladder.process(
                    vco_mix,
                    fc,
                    res,
                    3,
                    0.22 + 0.48 * acc_boost,
                    self.sr,
                );
                filt * env_val * (0.45 + 0.55 * self.velocity + 0.20 * acc_boost) * 0.72
            } else {
                0.0
            };

            let (cl, cr) = self.chorus.process(mono, mono, 0.45, 1.5, 0.16);
            let wl = self.dc_l.process(cl);
            let wr = self.dc_r.process(cr);
            out_l[s] = soft_limit(self.sat_l.process(wl * master * 1.15));
            out_r[s] = soft_limit(self.sat_r.process(wr * master * 1.15));
        }
    }
}

// ============================================================================
// Comprehensive Verification Suite (All 6 Engines, 72 Presets, 48k & 96k)
// ============================================================================

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::{vec};
    use super::*;

    const FORBIDDEN_TRADEMARKS: &[&str] = &[
        "yamaha",
        "cs-80",
        "vangelis",
        "blade runner",
        "moog",
        "roland",
        "jp-8000",
        "sh-101",
        "sequential",
        "prophet",
        "udo",
        "super gemini",
        "stranger things",
        "arturia",
        "swtd",
    ];

    fn check_trademarks(text: &str, context: &str) {
        let lower = text.to_lowercase();
        for &tm in FORBIDDEN_TRADEMARKS {
            assert!(
                !lower.contains(tm),
                "Forbidden trademark '{}' found in {}: '{}'",
                tm,
                context,
                text
            );
        }
    }

    fn verify_engine<E: SympInstrument>(mut engine: E, sr: f32, is_mono: bool) {
        engine.set_sample_rate(sr);

        // 1. Metadata & trademark hygiene
        check_trademarks(engine.instrument_id(), "instrument_id");
        check_trademarks(engine.display_name(), "display_name");
        check_trademarks(engine.category(), "category");

        // 2. Parameter count >= 16 and clean round-trip
        let specs = engine.param_specs();
        assert!(
            specs.len() >= 16,
            "{}: expected >= 16 params, got {}",
            engine.display_name(),
            specs.len()
        );
        for spec in specs {
            check_trademarks(spec.name, "param name");
            let mid = spec.clamp(0.5 * (spec.min + spec.max));
            engine.set_param(spec.id, mid);
            let got = engine.get_param(spec.id);
            assert!(
                (got - mid).abs() < 1e-4,
                "{} param {} round-trip failed: set {}, got {}",
                engine.display_name(),
                spec.name,
                mid,
                got
            );
        }

        // 3. Preset count >= 12 and every preset renders finite, bounded, audible stereo audio
        let pcount = engine.preset_count();
        assert!(
            pcount >= 12,
            "{}: expected >= 12 presets, got {}",
            engine.display_name(),
            pcount
        );

        let block_len = if sr > 60_000.0 { 8192 } else { 4096 };
        let mut out_l = vec![0.0_f32; block_len];
        let mut out_r = vec![0.0_f32; block_len];

        let chord_events: &[SympEvent] = if is_mono {
            &[
                SympEvent {
                    sample_offset: 0,
                    kind: SympEventKind::NoteOn {
                        note: 48,
                        velocity: 0.92,
                    },
                },
                SympEvent {
                    sample_offset: 1200,
                    kind: SympEventKind::NoteOn {
                        note: 55,
                        velocity: 0.85,
                    },
                },
            ]
        } else {
            &[
                SympEvent {
                    sample_offset: 0,
                    kind: SympEventKind::NoteOn {
                        note: 57,
                        velocity: 0.88,
                    },
                },
                SympEvent {
                    sample_offset: 16,
                    kind: SympEventKind::NoteOn {
                        note: 64,
                        velocity: 0.84,
                    },
                },
                SympEvent {
                    sample_offset: 32,
                    kind: SympEventKind::NoteOn {
                        note: 69,
                        velocity: 0.82,
                    },
                },
            ]
        };

        for p in 0..pcount {
            let meta = engine.preset_meta(p);
            check_trademarks(meta.name, "preset name");
            check_trademarks(meta.category, "preset category");

            engine.reset();
            engine.load_preset(p);
            out_l.fill(0.0);
            out_r.fill(0.0);

            // Render two blocks so slow pad attacks also bloom cleanly
            engine.process(chord_events, &mut out_l, &mut out_r);
            let mut peak = 0.0_f32;
            let mut energy = 0.0_f32;
            for i in 0..block_len {
                let l = out_l[i];
                let r = out_r[i];
                assert!(
                    l.is_finite() && r.is_finite(),
                    "{} preset {} produced non-finite sample at sr={}",
                    engine.display_name(),
                    meta.name,
                    sr
                );
                peak = peak.max(l.abs()).max(r.abs());
                energy += l * l + r * r;
            }
            if energy < 1e-4 {
                engine.process(&[], &mut out_l, &mut out_r);
                for i in 0..block_len {
                    let l = out_l[i];
                    let r = out_r[i];
                    assert!(l.is_finite() && r.is_finite());
                    peak = peak.max(l.abs()).max(r.abs());
                    energy += l * l + r * r;
                }
            }
            assert!(
                peak <= 1.0,
                "{} preset {} exceeded peak 1.0 (peak={}) at sr={}",
                engine.display_name(),
                meta.name,
                peak,
                sr
            );
            assert!(
                peak > 0.005 && energy > 1e-4,
                "{} preset {} was silent (peak={}, energy={}) at sr={}",
                engine.display_name(),
                meta.name,
                peak,
                energy,
                sr
            );
        }

        // 4. Bit-determinism across reset() & replay
        let mut l1 = vec![0.0_f32; 1024];
        let mut r1 = vec![0.0_f32; 1024];
        let mut l2 = vec![0.0_f32; 1024];
        let mut r2 = vec![0.0_f32; 1024];

        engine.reset();
        engine.load_preset(0);
        engine.process(chord_events, &mut l1, &mut r1);

        engine.reset();
        engine.load_preset(0);
        engine.process(chord_events, &mut l2, &mut r2);

        for i in 0..1024 {
            assert_eq!(
                l1[i].to_bits(),
                l2[i].to_bits(),
                "{} L non-deterministic at sample {}",
                engine.display_name(),
                i
            );
            assert_eq!(
                r1[i].to_bits(),
                r2[i].to_bits(),
                "{} R non-deterministic at sample {}",
                engine.display_name(),
                i
            );
        }
    }

    #[test]
    fn test_offworld_48k_and_96k() {
        verify_engine(SympOffworldEngine::new(48_000.0), 48_000.0, false);
        verify_engine(SympOffworldEngine::new(96_000.0), 96_000.0, false);
    }

    #[test]
    fn test_muse8_48k_and_96k() {
        verify_engine(SympMuse8Engine::new(48_000.0), 48_000.0, false);
        verify_engine(SympMuse8Engine::new(96_000.0), 96_000.0, false);
    }

    #[test]
    fn test_sub37_48k_and_96k() {
        verify_engine(SympSub37Engine::new(48_000.0), 48_000.0, true);
        verify_engine(SympSub37Engine::new(96_000.0), 96_000.0, true);
    }

    #[test]
    fn test_supersaw98_48k_and_96k() {
        verify_engine(SympSupersaw98Engine::new(48_000.0), 48_000.0, false);
        verify_engine(SympSupersaw98Engine::new(96_000.0), 96_000.0, false);
    }

    #[test]
    fn test_binaural_g_48k_and_96k() {
        verify_engine(SympBinauralGEngine::new(48_000.0), 48_000.0, false);
        verify_engine(SympBinauralGEngine::new(96_000.0), 96_000.0, false);
    }

    #[test]
    fn test_acid101_48k_and_96k() {
        verify_engine(SympAcid101Engine::new(48_000.0), 48_000.0, true);
        verify_engine(SympAcid101Engine::new(96_000.0), 96_000.0, true);
    }

    #[test]
    fn test_total_preset_and_param_counts() {
        let total_presets = OFFWORLD_PRESET_COUNT
            + MUSE8_PRESET_COUNT
            + SUB37_PRESET_COUNT
            + SUPERSAW98_PRESET_COUNT
            + BINAURAL_G_PRESET_COUNT
            + ACID101_PRESET_COUNT;
        assert_eq!(total_presets, 72);
    }
}
