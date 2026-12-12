//! Project SYMP — Spectral Drone, Granular Piano, Granular Texture, Generative Chord & 90s Digital Poly Engines.
//!
//! Five flagship, studio-polished, zero-external-dependency, zero-allocation-in-RT,
//! bit-deterministic pure-Rust `SympInstrument` engines:
//!
//! 1. [`SympVoidDroneEngine`] (`"org.symp.void_drone"`, `"SYMP Abyss"`, `"Spectral"`) —
//!    4-algorithm morphable dark spectral soundscape & chaotic drone synthesizer
//!    (`HarmonicSwarm`, `WavefoldChaos`, `FormantChoir`, `SubMetallic`) with continuous
//!    `Warp`, `Seed`, `Basis`, `Tilt`, `Drone Hold`, stereo resonant delay, and dark cavern reverb.
//! 2. [`SympGrainPianoEngine`] (`"org.symp.grain_piano"`, `"SYMP ShimmerGrand"`, `"Hybrid Keys"`) —
//!    Physical felt-hammer 6-mode stiff-string modal piano with sympathetic resonance coupled
//!    directly into a 16-grain stereo shimmer cloud (`+12/+7/-12 st`, reverse, freeze) and hall reverb.
//! 3. [`SympMonsoonEngine`] (`"org.symp.monsoon"`, `"SYMP Mist"`, `"Granular"`) —
//!    Polyphonic granular texture synthesizer with morphable internal harmonic source,
//!    24 dB Cytomic SVF, 16 overlapping Hann-windowed grains (`Position`, `Size`, `Density`,
//!    `Texture`, `Pitch`, `Stereo Spread`, `Feedback`, `Freeze`), and diffuse plate reverb.
//! 4. [`SympChordRunEngine`] (`"org.symp.chord_run"`, `"SYMP Arpeggia"`, `"Generative"`) —
//!    One-finger generative chord progression & arpeggio runner with 7 scales/modes
//!    (`Major`, `Minor`, `Dorian`, `Lydian`, `Synthwave`, `LoFi7th`, `Chip8Bit`),
//!    4 switchable synth tones (`WarmAnalog`, `CrystalBell`, `Retro8Bit`, `LushPad`),
//!    chord strum, rhythmic arp modes, chorus, delay, and reverb.
//! 5. [`SympDigital990Engine`] (`"org.symp.digital990"`, `"SYMP Crystal-4"`, `"Digital Poly"`) —
//!    90s 4-tone layered crystalline digital synthesizer (Harmonic Body, Bell/FM, Glassy
//!    Transient, Lush Pad/Choir) with ring/cross-mod sparkle, resonant TVF, stereo chorus,
//!    and glossy hall reverb.
//!
//! Hard real-time & numerical invariants:
//! - Zero external dependencies beyond `symp-model`
//! - Strict 0 heap allocations in `process()`, `set_param()`, `load_preset()`, `set_sample_rate()`, `reset()`
//! - Sample-rate-invariant time constants across 44.1 kHz, 48 kHz, 96 kHz, 192 kHz
//! - Bit-deterministic (`DetRng`), zero NaNs/Infs, bounded stereo output (`peak <= 1.0`)

use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument};

use crate::primitives::{Adaa1Tanh, CytomicSvf, PlateReverb, PolyBlepOsc, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::space::soft_limit;

// ============================================================================
// Shared Real-Time DSP Building Blocks (0-Alloc in RT Paths)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EnvStage {
    Idle,
    Attack,
    Decay,
    Sustain,
    Release,
}

#[derive(Debug, Clone, Copy)]
struct AdsrEnv {
    stage: EnvStage,
    level: f32,
}

impl AdsrEnv {
    const fn new() -> Self {
        Self {
            stage: EnvStage::Idle,
            level: 0.0,
        }
    }

    fn reset(&mut self) {
        self.stage = EnvStage::Idle;
        self.level = 0.0;
    }

    fn trigger(&mut self) {
        self.stage = EnvStage::Attack;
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
    fn next(&mut self, a_s: f32, d_s: f32, sus: f32, r_s: f32, sr: f32) -> f32 {
        let sr = sr.max(8000.0);
        let a = a_s.max(0.001);
        let d = d_s.max(0.002);
        let s = sus.clamp(0.0, 1.0);
        let r = r_s.max(0.004);

        match self.stage {
            EnvStage::Idle => 0.0,
            EnvStage::Attack => {
                self.level += 1.0 / (a * sr);
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = EnvStage::Decay;
                }
                self.level
            }
            EnvStage::Decay => {
                let c = 1.0 - (-4.6 / (d * sr)).exp();
                self.level += c * (s - self.level);
                if (self.level - s).abs() < 1e-4 {
                    self.level = s;
                    self.stage = EnvStage::Sustain;
                }
                self.level
            }
            EnvStage::Sustain => {
                let c = 1.0 - (-4.6 / (0.02 * sr)).exp();
                self.level += c * (s - self.level);
                self.level
            }
            EnvStage::Release => {
                let c = 1.0 - (-4.6 / (r * sr)).exp();
                self.level += c * (0.0 - self.level);
                if self.level < 1e-4 {
                    self.level = 0.0;
                    self.stage = EnvStage::Idle;
                }
                self.level
            }
        }
    }
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

#[inline]
fn hash_f32(seed: u32, salt: u32) -> f32 {
    let h = hash_u32(seed.wrapping_mul(374_761_393).wrapping_add(salt.wrapping_mul(668_265_263)));
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}

#[inline]
fn pan_gains(pan: f32) -> (f32, f32) {
    let p = (pan.clamp(-1.0, 1.0) + 1.0) * 0.25 * PI;
    (p.cos(), p.sin())
}

const DELAY_BUF_LEN: usize = 65536; // ~1.36 s @ 48 kHz, ~0.68 s @ 96 kHz
const DELAY_BUF_MASK: usize = DELAY_BUF_LEN - 1;

#[derive(Clone)]
struct StereoDelay {
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    write_idx: usize,
    lp_l: f32,
    lp_r: f32,
    mod_phase: f32,
}

impl StereoDelay {
    fn new() -> Self {
        Self {
            buf_l: vec![0.0; DELAY_BUF_LEN],
            buf_r: vec![0.0; DELAY_BUF_LEN],
            write_idx: 0,
            lp_l: 0.0,
            lp_r: 0.0,
            mod_phase: 0.0,
        }
    }

    fn clear(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.lp_l = 0.0;
        self.lp_r = 0.0;
        self.mod_phase = 0.0;
    }

    #[inline]
    fn read_linear(buf: &[f32], w: usize, delay_samps: f32) -> f32 {
        let d = delay_samps.clamp(1.0, (DELAY_BUF_LEN - 4) as f32);
        let fl = d.floor();
        let i0 = w.wrapping_sub(fl as usize) & DELAY_BUF_MASK;
        let i1 = w.wrapping_sub(fl as usize + 1) & DELAY_BUF_MASK;
        let frac = d - fl;
        buf[i0] + frac * (buf[i1] - buf[i0])
    }

    #[inline]
    fn process(
        &mut self,
        in_l: f32,
        in_r: f32,
        time_s: f32,
        feedback: f32,
        damp: f32,
        cross: f32,
        mod_depth_ms: f32,
        sr: f32,
    ) -> (f32, f32) {
        let sr = sr.max(8000.0);
        self.mod_phase += 0.37 / sr;
        if self.mod_phase >= 1.0 {
            self.mod_phase -= 1.0;
        }
        let mod_samps = (self.mod_phase * TAU).sin() * mod_depth_ms * 0.001 * sr;
        let d_l = (time_s * sr + mod_samps).clamp(4.0, (DELAY_BUF_LEN - 8) as f32);
        let d_r = (time_s * 1.17 * sr - mod_samps).clamp(4.0, (DELAY_BUF_LEN - 8) as f32);

        let rd_l = Self::read_linear(&self.buf_l, self.write_idx, d_l);
        let rd_r = Self::read_linear(&self.buf_r, self.write_idx, d_r);

        let fc = 9500.0 * (1200.0 / 9500.0_f32).powf(damp.clamp(0.0, 1.0));
        let a = (-TAU * fc / sr).exp().clamp(0.05, 0.99);
        self.lp_l = (1.0 - a) * rd_l + a * self.lp_l;
        self.lp_r = (1.0 - a) * rd_r + a * self.lp_r;

        let fb = feedback.clamp(0.0, 0.92);
        let c = cross.clamp(0.0, 1.0);
        let fb_l = (1.0 - c) * self.lp_l + c * self.lp_r;
        let fb_r = (1.0 - c) * self.lp_r + c * self.lp_l;

        self.buf_l[self.write_idx] = (in_l + fb * fb_l).tanh();
        self.buf_r[self.write_idx] = (in_r + fb * fb_r).tanh();
        self.write_idx = (self.write_idx + 1) & DELAY_BUF_MASK;

        (self.lp_l, self.lp_r)
    }
}

const CHORUS_BUF_LEN: usize = 2048;
const CHORUS_BUF_MASK: usize = CHORUS_BUF_LEN - 1;

#[derive(Clone)]
struct StereoChorus {
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    write_idx: usize,
    phase: f32,
}

impl StereoChorus {
    fn new() -> Self {
        Self {
            buf_l: vec![0.0; CHORUS_BUF_LEN],
            buf_r: vec![0.0; CHORUS_BUF_LEN],
            write_idx: 0,
            phase: 0.0,
        }
    }

    fn clear(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.phase = 0.0;
    }

    #[inline]
    fn read_linear(buf: &[f32], w: usize, delay: f32) -> f32 {
        let d = delay.clamp(1.0, (CHORUS_BUF_LEN - 4) as f32);
        let fl = d.floor();
        let i0 = w.wrapping_sub(fl as usize) & CHORUS_BUF_MASK;
        let i1 = w.wrapping_sub(fl as usize + 1) & CHORUS_BUF_MASK;
        let frac = d - fl;
        buf[i0] + frac * (buf[i1] - buf[i0])
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32, rate_hz: f32, depth_ms: f32, sr: f32) -> (f32, f32) {
        let sr = sr.max(8000.0);
        self.buf_l[self.write_idx] = in_l;
        self.buf_r[self.write_idx] = in_r;

        self.phase += rate_hz / sr;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }
        let s1 = (self.phase * TAU).sin();
        let s2 = (self.phase * TAU + PI * 0.5).sin();

        let base_samps = 0.0075 * sr;
        let mod_samps = depth_ms * 0.001 * sr;
        let wl = Self::read_linear(&self.buf_l, self.write_idx, base_samps + s1 * mod_samps);
        let wr = Self::read_linear(&self.buf_r, self.write_idx, base_samps + s2 * mod_samps);

        self.write_idx = (self.write_idx + 1) & CHORUS_BUF_MASK;
        (wl, wr)
    }
}

const GRAIN_BUF_LEN: usize = 65536;
const GRAIN_BUF_MASK: usize = GRAIN_BUF_LEN - 1;
const GRAIN_COUNT: usize = 16;

#[derive(Debug, Clone, Copy)]
struct Grain {
    active: bool,
    pos: f32,
    inc: f32,
    phase: f32,
    phase_inc: f32,
    pan_l: f32,
    pan_r: f32,
    gain: f32,
}

impl Grain {
    const fn inactive() -> Self {
        Self {
            active: false,
            pos: 0.0,
            inc: 1.0,
            phase: 0.0,
            phase_inc: 0.0,
            pan_l: 0.707,
            pan_r: 0.707,
            gain: 1.0,
        }
    }
}

#[derive(Clone)]
struct GrainCloud16 {
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    write_idx: usize,
    grains: [Grain; GRAIN_COUNT],
    spawn_accum: f32,
    fb_l: f32,
    fb_r: f32,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
}

impl GrainCloud16 {
    fn new() -> Self {
        Self {
            buf_l: vec![0.0; GRAIN_BUF_LEN],
            buf_r: vec![0.0; GRAIN_BUF_LEN],
            write_idx: 0,
            grains: [Grain::inactive(); GRAIN_COUNT],
            spawn_accum: 0.0,
            fb_l: 0.0,
            fb_r: 0.0,
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
        }
    }

    fn clear(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        for g in &mut self.grains {
            *g = Grain::inactive();
        }
        self.spawn_accum = 0.0;
        self.fb_l = 0.0;
        self.fb_r = 0.0;
        self.sat_l.clear();
        self.sat_r.clear();
    }

    #[inline]
    fn read_buf(buf: &[f32], pos: f32) -> f32 {
        let len = GRAIN_BUF_LEN as f32;
        let wrapped = pos.rem_euclid(len);
        let i0 = wrapped as usize & GRAIN_BUF_MASK;
        let i1 = (i0 + 1) & GRAIN_BUF_MASK;
        let frac = wrapped - wrapped.floor();
        buf[i0] + frac * (buf[i1] - buf[i0])
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn process(
        &mut self,
        in_l: f32,
        in_r: f32,
        position: f32,
        size_s: f32,
        density: f32,
        pitch_st: f32,
        reverse_prob: f32,
        spray: f32,
        width: f32,
        feedback: f32,
        freeze: bool,
        sr: f32,
        rng: &mut DetRng,
    ) -> (f32, f32) {
        let sr = sr.max(8000.0);
        if !freeze {
            let fb = feedback.clamp(0.0, 0.85);
            let wl = self.sat_l.process(in_l + fb * self.fb_l);
            let wr = self.sat_r.process(in_r + fb * self.fb_r);
            self.buf_l[self.write_idx] = wl;
            self.buf_r[self.write_idx] = wr;
            self.write_idx = (self.write_idx + 1) & GRAIN_BUF_MASK;
        }

        // Spawn rate: 3 .. 44 grains/sec
        let grains_per_sec = 3.0 + density.clamp(0.0, 1.0) * 41.0;
        self.spawn_accum += grains_per_sec / sr;
        if self.spawn_accum >= 1.0 {
            self.spawn_accum -= 1.0;
            // Find an inactive slot or steal the oldest (highest phase)
            let mut slot = 0usize;
            let mut max_phase = -1.0_f32;
            for (i, g) in self.grains.iter().enumerate() {
                if !g.active {
                    slot = i;
                    break;
                }
                if g.phase > max_phase {
                    max_phase = g.phase;
                    slot = i;
                }
            }

            let dur_samps = (size_s.clamp(0.015, 0.45) * sr).max(64.0);
            let max_lookback = (GRAIN_BUF_LEN as f32 * 0.72).min(sr * 1.1);
            let base_delay = 64.0 + position.clamp(0.0, 1.0) * max_lookback;
            let jitter = rng.next_bipolar() * spray.clamp(0.0, 1.0) * (max_lookback * 0.35);
            let start_delay = (base_delay + jitter).clamp(64.0, (GRAIN_BUF_LEN - 128) as f32);
            let start_pos = (self.write_idx as f32 - start_delay).rem_euclid(GRAIN_BUF_LEN as f32);

            let pitch_jitter = rng.next_bipolar() * spray.clamp(0.0, 1.0) * 0.12;
            let ratio = 2.0_f32.powf((pitch_st + pitch_jitter) / 12.0).clamp(0.25, 4.0);
            let rev = (rng.next_bipolar() * 0.5 + 0.5) < reverse_prob.clamp(0.0, 1.0);
            let inc = if rev { -ratio } else { ratio };

            let pan = rng.next_bipolar() * width.clamp(0.0, 1.0);
            let (pl, pr) = pan_gains(pan);

            self.grains[slot] = Grain {
                active: true,
                pos: start_pos,
                inc,
                phase: 0.0,
                phase_inc: 1.0 / dur_samps,
                pan_l: pl,
                pan_r: pr,
                gain: 0.42,
            };
        }

        let mut sum_l = 0.0_f32;
        let mut sum_r = 0.0_f32;
        for g in &mut self.grains {
            if !g.active {
                continue;
            }
            // Smooth Hann window
            let win = 0.5 * (1.0 - (g.phase * TAU).cos());
            let sl = Self::read_buf(&self.buf_l, g.pos);
            let sr_s = Self::read_buf(&self.buf_r, g.pos);
            let amp = win * g.gain;
            sum_l += sl * amp * g.pan_l;
            sum_r += sr_s * amp * g.pan_r;

            g.pos = (g.pos + g.inc).rem_euclid(GRAIN_BUF_LEN as f32);
            g.phase += g.phase_inc;
            if g.phase >= 1.0 {
                g.active = false;
            }
        }

        self.fb_l = sum_l * 0.72;
        self.fb_r = sum_r * 0.72;
        (sum_l, sum_r)
    }
}

// ============================================================================
// ENGINE 1: SympVoidDroneEngine ("org.symp.void_drone", "SYMP Abyss")
// ============================================================================

pub const VOID_DRONE_PARAM_COUNT: usize = 17;
pub const VOID_DRONE_PRESET_COUNT: usize = 12;

/// Synthesis algorithm for `SympVoidDroneEngine`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoidAlgorithm {
    HarmonicSwarm = 0,
    WavefoldChaos = 1,
    FormantChoir = 2,
    SubMetallic = 3,
}

impl VoidAlgorithm {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::HarmonicSwarm,
            1 => Self::WavefoldChaos,
            2 => Self::FormantChoir,
            _ => Self::SubMetallic,
        }
    }
}

pub const VOID_DRONE_PARAM_SPECS: [ParamSpec; VOID_DRONE_PARAM_COUNT] = [
    ParamSpec::new(0, "Algorithm", "Core", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(1, "Warp", "Core", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(2, "Seed", "Core", 0.0, 127.0, 24.0, "", true),
    ParamSpec::new(3, "Basis", "Core", 24.0, 84.0, 40.0, "st", false),
    ParamSpec::new(4, "Tilt", "Filter", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(5, "Span", "Core", 0.0, 1.0, 0.55, "", false),
    ParamSpec::new(6, "Drone Hold", "VCA", 0.0, 1.0, 0.65, "", false),
    ParamSpec::new(7, "Attack", "VCA", 0.005, 4.0, 0.35, "s", false),
    ParamSpec::new(8, "Release", "VCA", 0.02, 6.0, 1.2, "s", false),
    ParamSpec::new(9, "Glide", "Core", 0.0, 2.0, 0.15, "s", false),
    ParamSpec::new(10, "Drift", "Mod", 0.0, 1.0, 0.32, "", false),
    ParamSpec::new(11, "Delay Time", "Delay", 0.02, 0.85, 0.34, "s", false),
    ParamSpec::new(12, "Delay Feed", "Delay", 0.0, 0.90, 0.52, "", false),
    ParamSpec::new(13, "Delay Mix", "Delay", 0.0, 1.0, 0.36, "", false),
    ParamSpec::new(14, "Cavern Size", "Space", 0.0, 1.0, 0.78, "", false),
    ParamSpec::new(15, "Cavern Mix", "Space", 0.0, 1.0, 0.44, "", false),
    ParamSpec::new(16, "Master Gain", "Out", 0.0, 1.0, 0.80, "", false),
];

#[derive(Debug, Clone, Copy)]
pub struct VoidDronePreset {
    pub name: &'static str,
    pub category: &'static str,
    pub params: [f32; VOID_DRONE_PARAM_COUNT],
}

pub const VOID_DRONE_PRESETS: [VoidDronePreset; VOID_DRONE_PRESET_COUNT] = [
    VoidDronePreset {
        name: "Subterranean Cathedral",
        category: "Dark Drone",
        params: [0.0, 0.42, 17.0, 36.0, 0.36, 0.62, 0.75, 0.45, 2.2, 0.22, 0.35, 0.42, 0.58, 0.38, 0.86, 0.56, 0.82],
    },
    VoidDronePreset {
        name: "Metallic Tectonic Drift",
        category: "Metallic",
        params: [3.0, 0.66, 73.0, 33.0, 0.48, 0.74, 0.68, 0.25, 1.8, 0.35, 0.48, 0.29, 0.64, 0.42, 0.80, 0.48, 0.80],
    },
    VoidDronePreset {
        name: "Solar Wind Choir",
        category: "Choir",
        params: [2.0, 0.54, 41.0, 48.0, 0.52, 0.68, 0.72, 0.60, 2.4, 0.18, 0.42, 0.38, 0.50, 0.34, 0.84, 0.54, 0.82],
    },
    VoidDronePreset {
        name: "Wavefold Abyss",
        category: "Chaos",
        params: [1.0, 0.78, 92.0, 34.0, 0.34, 0.58, 0.65, 0.12, 1.4, 0.10, 0.52, 0.22, 0.62, 0.35, 0.76, 0.42, 0.78],
    },
    VoidDronePreset {
        name: "Frozen Glass Drone",
        category: "Crystalline",
        params: [3.0, 0.35, 108.0, 60.0, 0.64, 0.80, 0.78, 0.55, 2.6, 0.25, 0.28, 0.48, 0.66, 0.44, 0.90, 0.60, 0.78],
    },
    VoidDronePreset {
        name: "Industrial Turbine",
        category: "Industrial",
        params: [1.0, 0.88, 55.0, 31.0, 0.44, 0.42, 0.70, 0.08, 0.9, 0.06, 0.65, 0.14, 0.68, 0.32, 0.64, 0.34, 0.78],
    },
    VoidDronePreset {
        name: "Deep Space Beacon",
        category: "Sci-Fi",
        params: [0.0, 0.58, 119.0, 52.0, 0.58, 0.70, 0.55, 0.30, 2.8, 0.20, 0.38, 0.56, 0.72, 0.48, 0.88, 0.52, 0.80],
    },
    VoidDronePreset {
        name: "Harmonic Swarm Bloom",
        category: "Harmonic",
        params: [0.0, 0.62, 33.0, 45.0, 0.50, 0.85, 0.60, 0.75, 2.0, 0.14, 0.44, 0.33, 0.48, 0.36, 0.82, 0.50, 0.82],
    },
    VoidDronePreset {
        name: "Chaotic Pulse Texture",
        category: "Texture",
        params: [1.0, 0.72, 84.0, 41.0, 0.56, 0.76, 0.64, 0.15, 1.5, 0.12, 0.75, 0.19, 0.60, 0.45, 0.74, 0.40, 0.78],
    },
    VoidDronePreset {
        name: "Ritual Brass Drone",
        category: "Brass",
        params: [2.0, 0.32, 12.0, 38.0, 0.38, 0.52, 0.74, 0.40, 1.9, 0.28, 0.30, 0.36, 0.46, 0.30, 0.78, 0.46, 0.82],
    },
    VoidDronePreset {
        name: "Whispering Overtones",
        category: "Ethereal",
        params: [2.0, 0.76, 67.0, 55.0, 0.66, 0.88, 0.70, 0.80, 3.0, 0.20, 0.50, 0.44, 0.56, 0.42, 0.90, 0.58, 0.80],
    },
    VoidDronePreset {
        name: "Infinite Void Hold",
        category: "Drone",
        params: [3.0, 0.52, 99.0, 36.0, 0.40, 0.82, 0.95, 0.90, 3.5, 0.40, 0.40, 0.52, 0.74, 0.46, 0.92, 0.64, 0.80],
    },
];

pub struct SympVoidDroneEngine {
    sr: f32,
    params: [f32; VOID_DRONE_PARAM_COUNT],
    smooth: [Smoother; VOID_DRONE_PARAM_COUNT],
    // Pitch & gate state
    active_note: Option<u8>,
    target_midi: f32,
    current_midi: f32,
    pitch_bend_st: f32,
    velocity: f32,
    env: AdsrEnv,
    // 8-oscillator cluster phases
    osc_phases: [f32; 8],
    sub_phase: f32,
    drift_lfo1: f32,
    drift_lfo2: f32,
    // Formant filters (3 parallel bandpass L/R)
    formant_l: [CytomicSvf; 3],
    formant_r: [CytomicSvf; 3],
    // Field/Tilt filters + saturators + DC blockers
    field_l: CytomicSvf,
    field_r: CytomicSvf,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    // Effects
    delay: StereoDelay,
    reverb: Box<PlateReverb>,
    rng: DetRng,
}

impl SympVoidDroneEngine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut params = [0.0; VOID_DRONE_PARAM_COUNT];
        let mut smooth = [Smoother::new(0.0, 12.0, sr); VOID_DRONE_PARAM_COUNT];
        for i in 0..VOID_DRONE_PARAM_COUNT {
            params[i] = VOID_DRONE_PARAM_SPECS[i].default;
            smooth[i] = Smoother::new(params[i], 14.0, sr);
        }
        let mut eng = Self {
            sr,
            params,
            smooth,
            active_note: None,
            target_midi: 40.0,
            current_midi: 40.0,
            pitch_bend_st: 0.0,
            velocity: 0.85,
            env: AdsrEnv::new(),
            osc_phases: [0.0; 8],
            sub_phase: 0.0,
            drift_lfo1: 0.0,
            drift_lfo2: 0.25,
            formant_l: [CytomicSvf::new(); 3],
            formant_r: [CytomicSvf::new(); 3],
            field_l: CytomicSvf::new(),
            field_r: CytomicSvf::new(),
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
            delay: StereoDelay::new(),
            reverb: Box::new(PlateReverb::new(sr)),
            rng: DetRng::new(0x501D_D40E_9911_2026),
        };
        eng.load_preset(0);
        eng
    }

    fn handle_event(&mut self, ev: SympEventKind) {
        match ev {
            SympEventKind::NoteOn { note, velocity } => {
                self.active_note = Some(note);
                self.target_midi = note as f32;
                self.velocity = velocity.clamp(0.1, 1.0);
                self.env.trigger();
            }
            SympEventKind::NoteOff { note } => {
                if self.active_note == Some(note) {
                    self.active_note = None;
                    self.env.release();
                }
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_st = semitones.clamp(-12.0, 12.0);
            }
            SympEventKind::ControlChange { cc: 1, value } => {
                let v = value.clamp(0.0, 1.0);
                self.set_param(1, v);
            }
            _ => {}
        }
    }
}

impl SympInstrument for SympVoidDroneEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.void_drone"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Abyss"
    }

    fn category(&self) -> &'static str {
        "Spectral"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &VOID_DRONE_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < VOID_DRONE_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < VOID_DRONE_PARAM_COUNT {
            let clamped = VOID_DRONE_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = clamped;
            self.smooth[idx].set_target(clamped);
            if idx == 3 && self.active_note.is_none() {
                self.target_midi = clamped;
            }
        }
    }

    fn preset_count(&self) -> usize {
        VOID_DRONE_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(VOID_DRONE_PRESET_COUNT - 1);
        PresetMeta {
            index: idx,
            name: VOID_DRONE_PRESETS[idx].name,
            category: VOID_DRONE_PRESETS[idx].category,
            author: "Project SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(VOID_DRONE_PRESET_COUNT - 1);
        let p = &VOID_DRONE_PRESETS[idx];
        for i in 0..VOID_DRONE_PARAM_COUNT {
            let v = VOID_DRONE_PARAM_SPECS[i].clamp(p.params[i]);
            self.params[i] = v;
            self.smooth[i].reset(v);
        }
        if self.active_note.is_none() {
            self.target_midi = self.params[3];
            self.current_midi = self.params[3];
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        for s in &mut self.smooth {
            s.set_time_ms(14.0, self.sr);
        }
        self.dc_l.set_sample_rate(self.sr, 16.0);
        self.dc_r.set_sample_rate(self.sr, 16.0);
        self.reverb.set_sample_rate(self.sr);
    }

    fn reset(&mut self) {
        self.active_note = None;
        self.target_midi = self.params[3];
        self.current_midi = self.params[3];
        self.pitch_bend_st = 0.0;
        self.velocity = 0.85;
        self.env.reset();
        self.osc_phases = [0.0; 8];
        self.sub_phase = 0.0;
        self.drift_lfo1 = 0.0;
        self.drift_lfo2 = 0.25;
        for f in &mut self.formant_l {
            f.clear();
        }
        for f in &mut self.formant_r {
            f.clear();
        }
        self.field_l.clear();
        self.field_r.clear();
        self.sat_l.clear();
        self.sat_r.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.delay.clear();
        self.reverb.clear();
        self.rng = DetRng::new(0x501D_D40E_9911_2026);
        for i in 0..VOID_DRONE_PARAM_COUNT {
            self.smooth[i].reset(self.params[i]);
        }
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;
        let sr = self.sr;

        for i in 0..n {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let algo = VoidAlgorithm::from_u32(self.params[0].round() as u32);
            let warp = self.smooth[1].next();
            let seed = self.params[2].round() as u32;
            let basis_midi = self.smooth[3].next();
            let tilt = self.smooth[4].next();
            let span = self.smooth[5].next();
            let drone_hold = self.smooth[6].next();
            let atk = self.params[7];
            let rel = self.params[8];
            let glide_s = self.params[9];
            let drift = self.smooth[10].next();
            let d_time = self.smooth[11].next();
            let d_feed = self.smooth[12].next();
            let d_mix = self.smooth[13].next();
            let rev_size = self.smooth[14].next();
            let rev_mix = self.smooth[15].next();
            let master = self.smooth[16].next();

            // Target pitch: MIDI note if active, else Basis knob
            let goal_midi = if self.active_note.is_some() {
                self.target_midi
            } else {
                basis_midi
            };
            let glide_coeff = if glide_s < 0.002 {
                1.0
            } else {
                1.0 - (-1.0 / (glide_s * sr)).exp()
            };
            self.current_midi += glide_coeff * (goal_midi - self.current_midi);

            // Slow organic drift LFOs
            self.drift_lfo1 += (0.11 + 0.35 * drift) / sr;
            if self.drift_lfo1 >= 1.0 {
                self.drift_lfo1 -= 1.0;
            }
            self.drift_lfo2 += (0.17 + 0.51 * drift) / sr;
            if self.drift_lfo2 >= 1.0 {
                self.drift_lfo2 -= 1.0;
            }
            let d1 = (self.drift_lfo1 * TAU).sin() * drift;
            let d2 = (self.drift_lfo2 * TAU).sin() * drift;

            let f0 = midi_note_to_hz(self.current_midi + self.pitch_bend_st + d1 * 0.18).clamp(24.0, 4200.0);
            let warp_mod = (warp + d2 * 0.15).clamp(0.0, 1.0);

            // Sub anchor oscillator
            self.sub_phase += (f0 * 0.5) / sr;
            if self.sub_phase >= 1.0 {
                self.sub_phase -= 1.0;
            }
            let sub = (self.sub_phase * TAU).sin();

            let (mut raw_l, mut raw_r) = (0.0_f32, 0.0_f32);

            match algo {
                VoidAlgorithm::HarmonicSwarm => {
                    const BASE_RATIOS: [f32; 8] = [1.0, 1.003, 1.5, 2.0, 2.502, 3.0, 4.007, 5.011];
                    let fm_amt = warp_mod * 2.2;
                    let mut prev = sub;
                    for k in 0..8 {
                        let det = (hash_f32(seed, k as u32 + 1) * 2.0 - 1.0) * span * 0.045;
                        let ratio = BASE_RATIOS[k] * (1.0 + det);
                        let inc = (f0 * ratio / sr).clamp(0.0, 0.45);
                        self.osc_phases[k] += inc;
                        if self.osc_phases[k] >= 1.0 {
                            self.osc_phases[k] -= 1.0;
                        }
                        let ph = self.osc_phases[k] * TAU + fm_amt * prev * (0.25 + 0.1 * k as f32);
                        let s = ph.sin();
                        prev = s;
                        let harmonic_tilt = (1.0 / (1.0 + k as f32 * (1.1 - tilt * 0.8))).clamp(0.12, 1.0);
                        let pan = ((k as f32 / 7.0) * 2.0 - 1.0) * (0.3 + 0.7 * span);
                        let (pl, pr) = pan_gains(pan);
                        raw_l += s * harmonic_tilt * pl * 0.24;
                        raw_r += s * harmonic_tilt * pr * 0.24;
                    }
                    raw_l += sub * 0.28;
                    raw_r += sub * 0.28;
                }
                VoidAlgorithm::WavefoldChaos => {
                    let spread_st = span * 0.35;
                    let f_a = f0 * 2.0_f32.powf(-spread_st / 12.0);
                    let f_b = f0 * 2.0_f32.powf(spread_st / 12.0);
                    let mod_ratio = 1.0 + hash_f32(seed, 11) * 2.5 + warp_mod * 1.5;

                    self.osc_phases[0] = (self.osc_phases[0] + (f_a / sr).min(0.45)) % 1.0;
                    self.osc_phases[1] = (self.osc_phases[1] + (f_b / sr).min(0.45)) % 1.0;
                    self.osc_phases[2] = (self.osc_phases[2] + (f0 * mod_ratio / sr).min(0.45)) % 1.0;

                    let m = (self.osc_phases[2] * TAU).sin();
                    let fold_drive = 1.2 + warp_mod * 5.2;
                    let c_l = ((self.osc_phases[0] * TAU + m * warp_mod * 2.0).sin() * fold_drive).sin();
                    let c_r = ((self.osc_phases[1] * TAU - m * warp_mod * 2.0).sin() * fold_drive).sin();
                    // Second wavefold stage for rich chaotic overtones
                    let f_l = (c_l * (1.0 + warp_mod * 2.4)).sin();
                    let f_r = (c_r * (1.0 + warp_mod * 2.4)).sin();

                    raw_l = f_l * 0.48 + sub * 0.36;
                    raw_r = f_r * 0.48 + sub * 0.36;
                }
                VoidAlgorithm::FormantChoir => {
                    // 4 detuned sawtooth oscillators into 3 stereo formant bandpass filters
                    let mut src_l = 0.0_f32;
                    let mut src_r = 0.0_f32;
                    for k in 0..4 {
                        let det = ((k as f32 - 1.5) * 0.008 + (hash_f32(seed, k as u32 + 21) - 0.5) * 0.012)
                            * (0.25 + span);
                        let inc = (f0 * (1.0 + det) / sr).clamp(0.0, 0.45);
                        self.osc_phases[k] += inc;
                        if self.osc_phases[k] >= 1.0 {
                            self.osc_phases[k] -= 1.0;
                        }
                        let saw = self.osc_phases[k] * 2.0 - 1.0;
                        if k & 1 == 0 {
                            src_l += saw * 0.35;
                        } else {
                            src_r += saw * 0.35;
                        }
                    }
                    // Vowel formant interpolation driven by warp_mod
                    let f1 = 290.0 + warp_mod * 460.0;
                    let f2 = 780.0 + warp_mod * 1450.0;
                    let f3 = 2150.0 + warp_mod * 950.0;
                    let formants = [f1, f2, f3];
                    let gains = [1.0, 0.85, 0.55];
                    for m in 0..3 {
                        let fl = self.formant_l[m].process(src_l, formants[m], 4.8, SvfMode::Bp12, sr);
                        let fr = self.formant_r[m].process(src_r, formants[m] * 1.02, 4.8, SvfMode::Bp12, sr);
                        raw_l += fl * gains[m] * 1.4;
                        raw_r += fr * gains[m] * 1.4;
                    }
                    raw_l += sub * 0.25;
                    raw_r += sub * 0.25;
                }
                VoidAlgorithm::SubMetallic => {
                    const METALLIC: [f32; 6] = [1.0, 1.4142, 2.756, 4.19, 5.404, 7.13];
                    for k in 0..6 {
                        let seed_shift = (hash_f32(seed, k as u32 + 40) - 0.5) * 0.35 * warp_mod;
                        let ratio = (METALLIC[k] * (1.0 + seed_shift)).max(0.5);
                        let inc = (f0 * ratio / sr).clamp(0.0, 0.46);
                        self.osc_phases[k] += inc;
                        if self.osc_phases[k] >= 1.0 {
                            self.osc_phases[k] -= 1.0;
                        }
                        let s = (self.osc_phases[k] * TAU).sin();
                        let amp = 0.26 / (1.0 + k as f32 * 0.32);
                        let pan = (if k & 1 == 0 { -1.0 } else { 1.0 }) * (0.25 + 0.65 * span);
                        let (pl, pr) = pan_gains(pan);
                        raw_l += s * amp * pl;
                        raw_r += s * amp * pr;
                    }
                    raw_l += sub * 0.42;
                    raw_r += sub * 0.42;
                }
            }

            // Bipolar Field/Tilt filter (0..0.48 -> LP, 0.48..0.52 -> open, 0.52..1.0 -> HP)
            let (filt_l, filt_r) = if tilt < 0.48 {
                let norm = (tilt / 0.48).clamp(0.0, 1.0);
                let fc = 180.0 * (12_000.0 / 180.0_f32).powf(norm);
                (
                    self.field_l.process(raw_l, fc, 1.35, SvfMode::Lp24, sr),
                    self.field_r.process(raw_r, fc, 1.35, SvfMode::Lp24, sr),
                )
            } else if tilt > 0.52 {
                let norm = ((tilt - 0.52) / 0.48).clamp(0.0, 1.0);
                let fc = 60.0 * (3800.0 / 60.0_f32).powf(norm);
                (
                    self.field_l.process(raw_l, fc, 1.15, SvfMode::Hp12, sr),
                    self.field_r.process(raw_r, fc, 1.15, SvfMode::Hp12, sr),
                )
            } else {
                (raw_l, raw_r)
            };

            // VCA: max of ADSR envelope and continuous Drone Hold
            let env_val = self.env.next(atk, 0.25, 0.85, rel, sr) * self.velocity;
            let vca = env_val.max(drone_hold * 0.85);

            let dry_l = self.sat_l.process(filt_l * vca * 1.15);
            let dry_r = self.sat_r.process(filt_r * vca * 1.15);

            let (del_l, del_r) = self.delay.process(dry_l, dry_r, d_time, d_feed, 0.45, 0.35, 1.4, sr);
            let pre_l = dry_l * (1.0 - 0.5 * d_mix) + del_l * d_mix;
            let pre_r = dry_r * (1.0 - 0.5 * d_mix) + del_r * d_mix;

            let (rev_l, rev_r) = self.reverb.process(pre_l, pre_r, rev_size, 0.55);
            let mix_l = pre_l * (1.0 - 0.45 * rev_mix) + rev_l * rev_mix * 0.85;
            let mix_r = pre_r * (1.0 - 0.45 * rev_mix) + rev_r * rev_mix * 0.85;

            out_l[i] = soft_limit(self.dc_l.process(mix_l) * master);
            out_r[i] = soft_limit(self.dc_r.process(mix_r) * master);
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// ENGINE 2: SympGrainPianoEngine ("org.symp.grain_piano", "SYMP ShimmerGrand")
// ============================================================================

pub const GRAIN_PIANO_MAX_VOICES: usize = 8;
pub const GRAIN_PIANO_PARAM_COUNT: usize = 16;
pub const GRAIN_PIANO_PRESET_COUNT: usize = 12;

pub const GRAIN_PIANO_PARAM_SPECS: [ParamSpec; GRAIN_PIANO_PARAM_COUNT] = [
    ParamSpec::new(0, "Tone", "Piano", 0.0, 1.0, 0.62, "", false),
    ParamSpec::new(1, "Felt", "Piano", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(2, "Sympathetic", "Piano", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(3, "Damper", "Piano", 0.0, 1.0, 0.58, "", false),
    ParamSpec::new(4, "Cloud Mix", "Grain", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(5, "Grain Size", "Grain", 0.02, 0.40, 0.14, "s", false),
    ParamSpec::new(6, "Grain Density", "Grain", 0.0, 1.0, 0.55, "", false),
    ParamSpec::new(7, "Grain Pitch", "Grain", -12.0, 12.0, 12.0, "st", false),
    ParamSpec::new(8, "Reverse Prob", "Grain", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(9, "Spray", "Grain", 0.0, 1.0, 0.30, "", false),
    ParamSpec::new(10, "Freeze", "Grain", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(11, "Stereo Width", "Space", 0.0, 1.0, 0.78, "", false),
    ParamSpec::new(12, "Wobble", "Mod", 0.0, 1.0, 0.18, "", false),
    ParamSpec::new(13, "Hall Size", "Space", 0.0, 1.0, 0.74, "", false),
    ParamSpec::new(14, "Hall Mix", "Space", 0.0, 1.0, 0.38, "", false),
    ParamSpec::new(15, "Master Gain", "Out", 0.0, 1.0, 0.82, "", false),
];

#[derive(Debug, Clone, Copy)]
pub struct GrainPianoPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub params: [f32; GRAIN_PIANO_PARAM_COUNT],
}

pub const GRAIN_PIANO_PRESETS: [GrainPianoPreset; GRAIN_PIANO_PRESET_COUNT] = [
    GrainPianoPreset {
        name: "Concert Shimmer Grand",
        category: "Hybrid Piano",
        params: [0.76, 0.18, 0.48, 0.65, 0.42, 0.16, 0.52, 12.0, 0.15, 0.28, 0.0, 0.82, 0.10, 0.76, 0.40, 0.84],
    },
    GrainPianoPreset {
        name: "Midnight Felt Cloud",
        category: "Felt Piano",
        params: [0.42, 0.78, 0.54, 0.72, 0.56, 0.22, 0.62, 12.0, 0.35, 0.40, 0.0, 0.86, 0.26, 0.82, 0.50, 0.84],
    },
    GrainPianoPreset {
        name: "Octave Aurora Keys",
        category: "Shimmer",
        params: [0.68, 0.32, 0.50, 0.70, 0.64, 0.18, 0.72, 12.0, 0.30, 0.36, 0.0, 0.92, 0.22, 0.86, 0.54, 0.82],
    },
    GrainPianoPreset {
        name: "Fifths Cathedral Piano",
        category: "Harmonic",
        params: [0.64, 0.40, 0.60, 0.78, 0.58, 0.20, 0.65, 7.0, 0.25, 0.34, 0.0, 0.88, 0.18, 0.88, 0.56, 0.82],
    },
    GrainPianoPreset {
        name: "Reverse Memory Felt",
        category: "Ambient",
        params: [0.48, 0.70, 0.45, 0.68, 0.68, 0.24, 0.60, 0.0, 0.85, 0.45, 0.0, 0.84, 0.32, 0.80, 0.48, 0.84],
    },
    GrainPianoPreset {
        name: "Sub-Octave Deep Grand",
        category: "Cinematic",
        params: [0.58, 0.44, 0.52, 0.74, 0.50, 0.26, 0.54, -12.0, 0.20, 0.30, 0.0, 0.76, 0.16, 0.84, 0.46, 0.84],
    },
    GrainPianoPreset {
        name: "Frozen Glass Piano",
        category: "Pad Keys",
        params: [0.74, 0.25, 0.62, 0.82, 0.72, 0.28, 0.76, 12.0, 0.40, 0.42, 0.0, 0.94, 0.20, 0.90, 0.58, 0.82],
    },
    GrainPianoPreset {
        name: "Intimate Studio Felt",
        category: "Acoustic",
        params: [0.52, 0.82, 0.38, 0.54, 0.22, 0.10, 0.36, 0.0, 0.10, 0.18, 0.0, 0.58, 0.14, 0.52, 0.26, 0.86],
    },
    GrainPianoPreset {
        name: "Starlight Halo Keys",
        category: "Ethereal",
        params: [0.78, 0.28, 0.56, 0.76, 0.66, 0.12, 0.80, 12.0, 0.45, 0.52, 0.0, 0.95, 0.24, 0.86, 0.52, 0.82],
    },
    GrainPianoPreset {
        name: "Underwater Felt Drift",
        category: "Lo-Fi",
        params: [0.30, 0.90, 0.44, 0.70, 0.60, 0.25, 0.58, -5.0, 0.50, 0.46, 0.0, 0.80, 0.48, 0.84, 0.54, 0.84],
    },
    GrainPianoPreset {
        name: "Worn Tape Upright",
        category: "Vintage",
        params: [0.50, 0.62, 0.35, 0.50, 0.30, 0.12, 0.42, 0.0, 0.18, 0.24, 0.0, 0.64, 0.56, 0.62, 0.34, 0.86],
    },
    GrainPianoPreset {
        name: "Endless Amber Cloud",
        category: "Drone Keys",
        params: [0.60, 0.52, 0.68, 0.88, 0.70, 0.32, 0.78, 7.0, 0.55, 0.48, 0.0, 0.90, 0.28, 0.90, 0.60, 0.82],
    },
];

#[derive(Debug, Clone, Copy)]
struct PianoVoice {
    active: bool,
    held: bool,
    note: u8,
    age: u64,
    base_hz: f32,
    velocity: f32,
    pan: f32,
    phases: [f32; 6],
    partial_env: [f32; 6],
    hammer_env: f32,
    release_env: f32,
}

impl PianoVoice {
    const fn new() -> Self {
        Self {
            active: false,
            held: false,
            note: 60,
            age: 0,
            base_hz: 261.63,
            velocity: 0.8,
            pan: 0.0,
            phases: [0.0; 6],
            partial_env: [0.0; 6],
            hammer_env: 0.0,
            release_env: 0.0,
        }
    }

    fn trigger(&mut self, note: u8, velocity: f32, age: u64, felt: f32) {
        self.active = true;
        self.held = true;
        self.note = note;
        self.age = age;
        self.base_hz = midi_note_to_hz(note as f32).clamp(27.5, 4186.0);
        self.velocity = velocity.clamp(0.08, 1.0);
        // Natural keyboard stereo pan (low notes slightly left, high notes slightly right)
        self.pan = ((note as f32 - 60.0) / 36.0).clamp(-0.75, 0.75);
        self.phases = [0.0; 6];
        let bright = (0.35 + 0.65 * self.velocity) * (1.0 - 0.55 * felt);
        const BASE_AMPS: [f32; 6] = [1.0, 0.56, 0.34, 0.20, 0.12, 0.07];
        for k in 0..6 {
            let roll = bright.powi(k as i32);
            self.partial_env[k] = BASE_AMPS[k] * roll.max(0.04);
        }
        self.hammer_env = 0.28 * self.velocity * (1.0 - 0.6 * felt);
        self.release_env = 1.0;
    }

    fn release(&mut self) {
        self.held = false;
    }
}

pub struct SympGrainPianoEngine {
    sr: f32,
    params: [f32; GRAIN_PIANO_PARAM_COUNT],
    smooth: [Smoother; GRAIN_PIANO_PARAM_COUNT],
    voices: [PianoVoice; GRAIN_PIANO_MAX_VOICES],
    voice_counter: u64,
    pitch_bend_st: f32,
    wobble_phase: f32,
    symp_buf: Vec<f32>,
    symp_idx: usize,
    symp_lp: f32,
    tone_l: CytomicSvf,
    tone_r: CytomicSvf,
    cloud: GrainCloud16,
    reverb: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    rng: DetRng,
}

const SYMP_BUF_LEN: usize = 2048;
const SYMP_BUF_MASK: usize = SYMP_BUF_LEN - 1;

impl SympGrainPianoEngine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut params = [0.0; GRAIN_PIANO_PARAM_COUNT];
        let mut smooth = [Smoother::new(0.0, 12.0, sr); GRAIN_PIANO_PARAM_COUNT];
        for i in 0..GRAIN_PIANO_PARAM_COUNT {
            params[i] = GRAIN_PIANO_PARAM_SPECS[i].default;
            smooth[i] = Smoother::new(params[i], 12.0, sr);
        }
        let mut eng = Self {
            sr,
            params,
            smooth,
            voices: [PianoVoice::new(); GRAIN_PIANO_MAX_VOICES],
            voice_counter: 0,
            pitch_bend_st: 0.0,
            wobble_phase: 0.0,
            symp_buf: vec![0.0; SYMP_BUF_LEN],
            symp_idx: 0,
            symp_lp: 0.0,
            tone_l: CytomicSvf::new(),
            tone_r: CytomicSvf::new(),
            cloud: GrainCloud16::new(),
            reverb: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
            rng: DetRng::new(0x64A1_91A0_2026_7731),
        };
        eng.load_preset(0);
        eng
    }

    fn alloc_voice(&mut self, note: u8) -> usize {
        for (i, v) in self.voices.iter().enumerate() {
            if v.active && v.note == note {
                return i;
            }
        }
        for (i, v) in self.voices.iter().enumerate() {
            if !v.active {
                return i;
            }
        }
        // Steal oldest released, else oldest active
        let mut best = 0usize;
        let mut best_age = u64::MAX;
        let mut found_rel = false;
        for (i, v) in self.voices.iter().enumerate() {
            if !v.held {
                if !found_rel || v.age < best_age {
                    found_rel = true;
                    best = i;
                    best_age = v.age;
                }
            } else if !found_rel && v.age < best_age {
                best = i;
                best_age = v.age;
            }
        }
        best
    }

    fn handle_event(&mut self, ev: SympEventKind) {
        match ev {
            SympEventKind::NoteOn { note, velocity } => {
                self.voice_counter = self.voice_counter.wrapping_add(1);
                let slot = self.alloc_voice(note);
                let felt = self.params[1];
                self.voices[slot].trigger(note, velocity, self.voice_counter, felt);
            }
            SympEventKind::NoteOff { note } => {
                for v in &mut self.voices {
                    if v.active && v.note == note {
                        v.release();
                    }
                }
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_st = semitones.clamp(-12.0, 12.0);
            }
            SympEventKind::ControlChange { cc: 64, value } => {
                self.set_param(3, value.clamp(0.0, 1.0));
            }
            _ => {}
        }
    }
}

impl SympInstrument for SympGrainPianoEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.grain_piano"
    }

    fn display_name(&self) -> &'static str {
        "SYMP ShimmerGrand"
    }

    fn category(&self) -> &'static str {
        "Hybrid Keys"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &GRAIN_PIANO_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < GRAIN_PIANO_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < GRAIN_PIANO_PARAM_COUNT {
            let clamped = GRAIN_PIANO_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = clamped;
            self.smooth[idx].set_target(clamped);
        }
    }

    fn preset_count(&self) -> usize {
        GRAIN_PIANO_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(GRAIN_PIANO_PRESET_COUNT - 1);
        PresetMeta {
            index: idx,
            name: GRAIN_PIANO_PRESETS[idx].name,
            category: GRAIN_PIANO_PRESETS[idx].category,
            author: "Project SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(GRAIN_PIANO_PRESET_COUNT - 1);
        let p = &GRAIN_PIANO_PRESETS[idx];
        for i in 0..GRAIN_PIANO_PARAM_COUNT {
            let v = GRAIN_PIANO_PARAM_SPECS[i].clamp(p.params[i]);
            self.params[i] = v;
            self.smooth[i].reset(v);
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        for s in &mut self.smooth {
            s.set_time_ms(12.0, self.sr);
        }
        self.reverb.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 16.0);
        self.dc_r.set_sample_rate(self.sr, 16.0);
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            *v = PianoVoice::new();
        }
        self.voice_counter = 0;
        self.pitch_bend_st = 0.0;
        self.wobble_phase = 0.0;
        self.symp_buf.fill(0.0);
        self.symp_idx = 0;
        self.symp_lp = 0.0;
        self.tone_l.clear();
        self.tone_r.clear();
        self.cloud.clear();
        self.reverb.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.rng = DetRng::new(0x64A1_91A0_2026_7731);
        for i in 0..GRAIN_PIANO_PARAM_COUNT {
            self.smooth[i].reset(self.params[i]);
        }
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;
        let sr = self.sr;

        for i in 0..n {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let tone = self.smooth[0].next();
            let felt = self.smooth[1].next();
            let symp_amt = self.smooth[2].next();
            let damper = self.smooth[3].next();
            let cloud_mix = self.smooth[4].next();
            let grain_size = self.smooth[5].next();
            let grain_dens = self.smooth[6].next();
            let grain_pitch = self.smooth[7].next();
            let rev_prob = self.smooth[8].next();
            let spray = self.smooth[9].next();
            let freeze = self.params[10] >= 0.5;
            let width = self.smooth[11].next();
            let wobble = self.smooth[12].next();
            let hall_size = self.smooth[13].next();
            let hall_mix = self.smooth[14].next();
            let master = self.smooth[15].next();

            // Subtle tape wobble pitch modulation
            self.wobble_phase += (1.1 + 1.4 * wobble) / sr;
            if self.wobble_phase >= 1.0 {
                self.wobble_phase -= 1.0;
            }
            let wob_st = (self.wobble_phase * TAU).sin() * wobble * 0.14;
            let bend_mul = 2.0_f32.powf((self.pitch_bend_st + wob_st) / 12.0);

            let mut piano_l = 0.0_f32;
            let mut piano_r = 0.0_f32;
            let hammer_decay = (-1.0 / (0.008 * sr)).exp();
            let rel_tau = 0.09 + damper * 1.45;
            let rel_coeff = (-1.0 / (rel_tau * sr)).exp();

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                let f0 = v.base_hz * bend_mul;
                // Piano string inharmonicity B scales slightly with register
                let stiff_b = 0.00018 + 0.00035 * ((v.note as f32 - 36.0) / 60.0).clamp(0.0, 1.0);
                let mut sum = 0.0_f32;

                for k in 0..6 {
                    let kf = (k + 1) as f32;
                    let freq = f0 * kf * (1.0 + stiff_b * kf * kf).sqrt();
                    if freq < sr * 0.45 {
                        v.phases[k] += freq / sr;
                        if v.phases[k] >= 1.0 {
                            v.phases[k] -= 1.0;
                        }
                        sum += (v.phases[k] * TAU).sin() * v.partial_env[k];
                    }
                    // Higher partials decay naturally faster; felt accelerates HF decay
                    let base_tau = (2.8 / (1.0 + 0.65 * kf * kf)) * (0.55 + 0.85 * damper) * (1.0 - 0.35 * felt);
                    let decay = (-1.0 / (base_tau.max(0.04) * sr)).exp();
                    v.partial_env[k] *= decay;
                }

                // Soft felt-hammer thump / transient
                if v.hammer_env > 1e-4 {
                    let knock = self.rng.next_bipolar() * v.hammer_env;
                    sum += knock;
                    v.hammer_env *= hammer_decay;
                }

                if !v.held {
                    v.release_env *= rel_coeff;
                }

                let sample = sum * v.velocity * v.release_env * 0.42;
                let (pl, pr) = pan_gains(v.pan * width);
                piano_l += sample * pl;
                piano_r += sample * pr;

                if v.release_env < 1e-4 || (v.partial_env[0] < 1e-4 && v.partial_env[1] < 1e-4) {
                    v.active = false;
                }
            }

            // Sympathetic string resonance comb bus
            let symp_delay = ((sr / 220.0) as usize).clamp(32, SYMP_BUF_LEN - 8);
            let s_rd = self.symp_buf[self.symp_idx.wrapping_sub(symp_delay) & SYMP_BUF_MASK];
            let s_rd2 = self.symp_buf[self.symp_idx.wrapping_sub((symp_delay * 2) / 3) & SYMP_BUF_MASK];
            self.symp_lp = 0.72 * self.symp_lp + 0.28 * (0.6 * s_rd + 0.4 * s_rd2);
            let mono_p = 0.5 * (piano_l + piano_r);
            self.symp_buf[self.symp_idx] = (mono_p + self.symp_lp * (0.55 + 0.32 * damper)).tanh();
            self.symp_idx = (self.symp_idx + 1) & SYMP_BUF_MASK;

            let dry_l = piano_l + self.symp_lp * symp_amt * 0.28;
            let dry_r = piano_r + self.symp_lp * symp_amt * 0.28;

            // Tone & felt warmth lowpass
            let fc = 1100.0 * (15_500.0 / 1100.0_f32).powf((tone * (1.0 - 0.45 * felt)).clamp(0.0, 1.0));
            let filt_l = self.tone_l.process(dry_l, fc, 0.75, SvfMode::Lp12, sr);
            let filt_r = self.tone_r.process(dry_r, fc, 0.75, SvfMode::Lp12, sr);

            // Direct coupling into 16-grain stereo shimmer cloud
            let (gr_l, gr_r) = self.cloud.process(
                filt_l,
                filt_r,
                0.28,
                grain_size,
                grain_dens,
                grain_pitch,
                rev_prob,
                spray,
                width,
                0.26,
                freeze,
                sr,
                &mut self.rng,
            );

            let pre_l = filt_l * (1.0 - 0.55 * cloud_mix) + gr_l * cloud_mix * 1.35;
            let pre_r = filt_r * (1.0 - 0.55 * cloud_mix) + gr_r * cloud_mix * 1.35;

            let (rev_l, rev_r) = self.reverb.process(pre_l, pre_r, hall_size, 0.42 + 0.3 * felt);
            let mix_l = pre_l * (1.0 - 0.35 * hall_mix) + rev_l * hall_mix * 0.85;
            let mix_r = pre_r * (1.0 - 0.35 * hall_mix) + rev_r * hall_mix * 0.85;

            out_l[i] = soft_limit(self.dc_l.process(mix_l) * master);
            out_r[i] = soft_limit(self.dc_r.process(mix_r) * master);
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// ENGINE 3: SympMonsoonEngine ("org.symp.monsoon", "SYMP Mist")
// ============================================================================

pub const MONSOON_MAX_VOICES: usize = 6;
pub const MONSOON_PARAM_COUNT: usize = 17;
pub const MONSOON_PRESET_COUNT: usize = 12;

pub const MONSOON_PARAM_SPECS: [ParamSpec; MONSOON_PARAM_COUNT] = [
    ParamSpec::new(0, "Source Wave", "Source", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(1, "Filter Cutoff", "Filter", 120.0, 16000.0, 4200.0, "Hz", false),
    ParamSpec::new(2, "Filter Res", "Filter", 0.5, 8.0, 1.2, "Q", false),
    ParamSpec::new(3, "Position", "Grain", 0.0, 1.0, 0.32, "", false),
    ParamSpec::new(4, "Size", "Grain", 0.015, 0.38, 0.14, "s", false),
    ParamSpec::new(5, "Density", "Grain", 0.0, 1.0, 0.62, "", false),
    ParamSpec::new(6, "Texture", "Grain", 0.0, 1.0, 0.44, "", false),
    ParamSpec::new(7, "Pitch", "Grain", -12.0, 12.0, 0.0, "st", false),
    ParamSpec::new(8, "Stereo Spread", "Grain", 0.0, 1.0, 0.82, "", false),
    ParamSpec::new(9, "Feedback", "Grain", 0.0, 0.82, 0.35, "", false),
    ParamSpec::new(10, "Freeze", "Grain", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(11, "Wet Mix", "Grain", 0.0, 1.0, 0.65, "", false),
    ParamSpec::new(12, "Attack", "Env", 0.005, 3.0, 0.18, "s", false),
    ParamSpec::new(13, "Release", "Env", 0.02, 5.0, 0.95, "s", false),
    ParamSpec::new(14, "Reverb Size", "Space", 0.0, 1.0, 0.78, "", false),
    ParamSpec::new(15, "Reverb Mix", "Space", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(16, "Master Gain", "Out", 0.0, 1.0, 0.80, "", false),
];

#[derive(Debug, Clone, Copy)]
pub struct MonsoonPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub params: [f32; MONSOON_PARAM_COUNT],
}

pub const MONSOON_PRESETS: [MonsoonPreset; MONSOON_PRESET_COUNT] = [
    MonsoonPreset {
        name: "Monsoon Rain Cloud",
        category: "Granular Pad",
        params: [0.30, 3800.0, 1.4, 0.35, 0.15, 0.68, 0.48, 0.0, 0.88, 0.40, 0.0, 0.68, 0.24, 1.4, 0.82, 0.50, 0.80],
    },
    MonsoonPreset {
        name: "Octave Mist Pad",
        category: "Shimmer",
        params: [0.55, 5400.0, 1.1, 0.42, 0.22, 0.72, 0.40, 12.0, 0.92, 0.46, 0.0, 0.74, 0.40, 1.8, 0.86, 0.56, 0.80],
    },
    MonsoonPreset {
        name: "Velvet Swirl Texture",
        category: "Texture",
        params: [0.18, 2200.0, 2.2, 0.50, 0.18, 0.60, 0.55, 0.0, 0.84, 0.44, 0.0, 0.70, 0.30, 1.5, 0.78, 0.48, 0.82],
    },
    MonsoonPreset {
        name: "Crystalline Downpour",
        category: "Crystalline",
        params: [0.78, 9200.0, 1.6, 0.22, 0.08, 0.86, 0.62, 12.0, 0.95, 0.36, 0.0, 0.72, 0.08, 1.1, 0.84, 0.52, 0.78],
    },
    MonsoonPreset {
        name: "Sub-Horizon Swell",
        category: "Dark Pad",
        params: [0.10, 1400.0, 1.8, 0.58, 0.28, 0.56, 0.35, -12.0, 0.76, 0.48, 0.0, 0.64, 0.55, 2.2, 0.88, 0.54, 0.82],
    },
    MonsoonPreset {
        name: "Shimmering Fifths Haze",
        category: "Harmonic",
        params: [0.62, 6400.0, 1.2, 0.38, 0.19, 0.74, 0.46, 7.0, 0.90, 0.42, 0.0, 0.72, 0.28, 1.6, 0.86, 0.54, 0.80],
    },
    MonsoonPreset {
        name: "Frozen Storm Eye",
        category: "Ambient",
        params: [0.44, 3400.0, 2.4, 0.45, 0.26, 0.78, 0.58, 0.0, 0.94, 0.54, 0.0, 0.78, 0.36, 2.4, 0.90, 0.60, 0.80],
    },
    MonsoonPreset {
        name: "Warm Analog Mist",
        category: "Warm Pad",
        params: [0.14, 2600.0, 1.5, 0.30, 0.16, 0.54, 0.32, 0.0, 0.74, 0.30, 0.0, 0.56, 0.22, 1.2, 0.74, 0.42, 0.82],
    },
    MonsoonPreset {
        name: "Reverse Vapor Drift",
        category: "Atmospheric",
        params: [0.85, 4800.0, 1.3, 0.64, 0.24, 0.66, 0.78, 5.0, 0.90, 0.46, 0.0, 0.76, 0.44, 1.9, 0.86, 0.56, 0.80],
    },
    MonsoonPreset {
        name: "Glass Canopy Bells",
        category: "Pluck Cloud",
        params: [0.68, 10500.0, 1.0, 0.18, 0.09, 0.80, 0.42, 12.0, 0.86, 0.34, 0.0, 0.62, 0.012, 1.3, 0.80, 0.48, 0.80],
    },
    MonsoonPreset {
        name: "Deep Indigo Wash",
        category: "Cinematic",
        params: [0.38, 1950.0, 2.0, 0.52, 0.30, 0.70, 0.52, -5.0, 0.88, 0.52, 0.0, 0.74, 0.50, 2.3, 0.88, 0.58, 0.80],
    },
    MonsoonPreset {
        name: "Golden Hour Granules",
        category: "Lush",
        params: [0.48, 5200.0, 1.2, 0.34, 0.17, 0.64, 0.38, 0.0, 0.85, 0.38, 0.0, 0.66, 0.20, 1.5, 0.82, 0.48, 0.82],
    },
];

#[derive(Debug, Clone, Copy)]
struct MonsoonVoice {
    active: bool,
    note: u8,
    age: u64,
    base_hz: f32,
    velocity: f32,
    phase_a: f32,
    phase_b: f32,
    phase_c: f32,
    env: AdsrEnv,
}

impl MonsoonVoice {
    const fn new() -> Self {
        Self {
            active: false,
            note: 60,
            age: 0,
            base_hz: 261.63,
            velocity: 0.8,
            phase_a: 0.0,
            phase_b: 0.0,
            phase_c: 0.0,
            env: AdsrEnv::new(),
        }
    }
}

pub struct SympMonsoonEngine {
    sr: f32,
    params: [f32; MONSOON_PARAM_COUNT],
    smooth: [Smoother; MONSOON_PARAM_COUNT],
    voices: [MonsoonVoice; MONSOON_MAX_VOICES],
    voice_counter: u64,
    pitch_bend_st: f32,
    svf_l: CytomicSvf,
    svf_r: CytomicSvf,
    cloud: GrainCloud16,
    reverb: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    rng: DetRng,
}

impl SympMonsoonEngine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut params = [0.0; MONSOON_PARAM_COUNT];
        let mut smooth = [Smoother::new(0.0, 12.0, sr); MONSOON_PARAM_COUNT];
        for i in 0..MONSOON_PARAM_COUNT {
            params[i] = MONSOON_PARAM_SPECS[i].default;
            smooth[i] = Smoother::new(params[i], 12.0, sr);
        }
        let mut eng = Self {
            sr,
            params,
            smooth,
            voices: [MonsoonVoice::new(); MONSOON_MAX_VOICES],
            voice_counter: 0,
            pitch_bend_st: 0.0,
            svf_l: CytomicSvf::new(),
            svf_r: CytomicSvf::new(),
            cloud: GrainCloud16::new(),
            reverb: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
            rng: DetRng::new(0x4050_0400_2026_8819),
        };
        eng.load_preset(0);
        eng
    }

    fn alloc_voice(&mut self, note: u8) -> usize {
        for (i, v) in self.voices.iter().enumerate() {
            if v.active && v.note == note {
                return i;
            }
        }
        for (i, v) in self.voices.iter().enumerate() {
            if !v.active {
                return i;
            }
        }
        let mut oldest = 0usize;
        let mut age = u64::MAX;
        for (i, v) in self.voices.iter().enumerate() {
            if v.age < age {
                age = v.age;
                oldest = i;
            }
        }
        oldest
    }

    fn handle_event(&mut self, ev: SympEventKind) {
        match ev {
            SympEventKind::NoteOn { note, velocity } => {
                self.voice_counter = self.voice_counter.wrapping_add(1);
                let slot = self.alloc_voice(note);
                let v = &mut self.voices[slot];
                v.active = true;
                v.note = note;
                v.age = self.voice_counter;
                v.base_hz = midi_note_to_hz(note as f32).clamp(24.0, 4800.0);
                v.velocity = velocity.clamp(0.1, 1.0);
                v.env.trigger();
            }
            SympEventKind::NoteOff { note } => {
                for v in &mut self.voices {
                    if v.active && v.note == note {
                        v.env.release();
                    }
                }
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_st = semitones.clamp(-12.0, 12.0);
            }
            _ => {}
        }
    }
}

impl SympInstrument for SympMonsoonEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.monsoon"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Mist"
    }

    fn category(&self) -> &'static str {
        "Granular"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &MONSOON_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < MONSOON_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < MONSOON_PARAM_COUNT {
            let clamped = MONSOON_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = clamped;
            self.smooth[idx].set_target(clamped);
        }
    }

    fn preset_count(&self) -> usize {
        MONSOON_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(MONSOON_PRESET_COUNT - 1);
        PresetMeta {
            index: idx,
            name: MONSOON_PRESETS[idx].name,
            category: MONSOON_PRESETS[idx].category,
            author: "Project SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(MONSOON_PRESET_COUNT - 1);
        let p = &MONSOON_PRESETS[idx];
        for i in 0..MONSOON_PARAM_COUNT {
            let v = MONSOON_PARAM_SPECS[i].clamp(p.params[i]);
            self.params[i] = v;
            self.smooth[i].reset(v);
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        for s in &mut self.smooth {
            s.set_time_ms(12.0, self.sr);
        }
        self.reverb.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 16.0);
        self.dc_r.set_sample_rate(self.sr, 16.0);
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            *v = MonsoonVoice::new();
        }
        self.voice_counter = 0;
        self.pitch_bend_st = 0.0;
        self.svf_l.clear();
        self.svf_r.clear();
        self.cloud.clear();
        self.reverb.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.rng = DetRng::new(0x4050_0400_2026_8819);
        for i in 0..MONSOON_PARAM_COUNT {
            self.smooth[i].reset(self.params[i]);
        }
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;
        let sr = self.sr;

        for i in 0..n {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let wave = self.smooth[0].next();
            let cutoff = self.smooth[1].next();
            let res = self.smooth[2].next();
            let pos = self.smooth[3].next();
            let size_s = self.smooth[4].next();
            let dens = self.smooth[5].next();
            let texture = self.smooth[6].next();
            let pitch_st = self.smooth[7].next();
            let spread = self.smooth[8].next();
            let fb = self.smooth[9].next();
            let freeze = self.params[10] >= 0.5;
            let wet = self.smooth[11].next();
            let atk = self.params[12];
            let rel = self.params[13];
            let rev_size = self.smooth[14].next();
            let rev_mix = self.smooth[15].next();
            let master = self.smooth[16].next();

            let bend_mul = 2.0_f32.powf(self.pitch_bend_st / 12.0);
            let mut src_l = 0.0_f32;
            let mut src_r = 0.0_f32;

            for (vi, v) in self.voices.iter_mut().enumerate() {
                if !v.active {
                    continue;
                }
                let env = v.env.next(atk, 0.25, 0.82, rel, sr);
                if !v.env.is_active() {
                    v.active = false;
                    continue;
                }

                let f0 = (v.base_hz * bend_mul).clamp(20.0, sr * 0.44);
                let det = 1.0045 + 0.004 * (vi as f32 * 0.2);
                v.phase_a = (v.phase_a + f0 / sr) % 1.0;
                v.phase_b = (v.phase_b + (f0 * det) / sr) % 1.0;
                v.phase_c = (v.phase_c + (f0 * 2.002).min(sr * 0.45) / sr) % 1.0;

                // Continuous morph: 0.0 Warm Detuned Saw -> 0.5 Harmonic Organ/Bell -> 1.0 Glassy Choir
                let saw = 0.5 * ((v.phase_a * 2.0 - 1.0) + (v.phase_b * 2.0 - 1.0));
                let bell = (v.phase_a * TAU + 1.4 * (v.phase_c * TAU).sin()).sin();
                let choir = 0.55 * (v.phase_a * TAU).sin()
                    + 0.30 * (v.phase_b * TAU * 2.0).sin()
                    + 0.15 * (v.phase_c * TAU * 1.5).sin();

                let sig = if wave < 0.5 {
                    let t = wave * 2.0;
                    saw * (1.0 - t) + bell * t
                } else {
                    let t = (wave - 0.5) * 2.0;
                    bell * (1.0 - t) + choir * t
                };

                let pan = ((vi as f32 / (MONSOON_MAX_VOICES - 1) as f32) * 2.0 - 1.0) * 0.65 * spread;
                let (pl, pr) = pan_gains(pan);
                let amp = env * v.velocity * 0.34;
                src_l += sig * amp * pl;
                src_r += sig * amp * pr;
            }

            let fl = self.svf_l.process(src_l, cutoff, res, SvfMode::Lp24, sr);
            let fr = self.svf_r.process(src_r, cutoff, res, SvfMode::Lp24, sr);

            let rev_prob = ((texture - 0.55) * 1.6).clamp(0.0, 0.75);
            let (gr_l, gr_r) = self.cloud.process(
                fl,
                fr,
                pos,
                size_s,
                dens,
                pitch_st,
                rev_prob,
                texture,
                spread,
                fb,
                freeze,
                sr,
                &mut self.rng,
            );

            let pre_l = fl * (1.0 - 0.65 * wet) + gr_l * wet * 1.25;
            let pre_r = fr * (1.0 - 0.65 * wet) + gr_r * wet * 1.25;

            let (rev_l, rev_r) = self.reverb.process(pre_l, pre_r, rev_size, 0.45);
            let mix_l = pre_l * (1.0 - 0.4 * rev_mix) + rev_l * rev_mix * 0.85;
            let mix_r = pre_r * (1.0 - 0.4 * rev_mix) + rev_r * rev_mix * 0.85;

            out_l[i] = soft_limit(self.dc_l.process(mix_l) * master);
            out_r[i] = soft_limit(self.dc_r.process(mix_r) * master);
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// ENGINE 4: SympChordRunEngine ("org.symp.chord_run", "SYMP Arpeggia")
// ============================================================================

pub const CHORD_RUN_PARAM_COUNT: usize = 16;
pub const CHORD_RUN_PRESET_COUNT: usize = 12;

/// Selectable harmonic scale / mode for `SympChordRunEngine`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChordScale {
    Major = 0,
    Minor = 1,
    Dorian = 2,
    Lydian = 3,
    Synthwave = 4,
    LoFi7th = 5,
    Chip8Bit = 6,
}

impl ChordScale {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Major,
            1 => Self::Minor,
            2 => Self::Dorian,
            3 => Self::Lydian,
            4 => Self::Synthwave,
            5 => Self::LoFi7th,
            _ => Self::Chip8Bit,
        }
    }

    /// Returns 4 chord intervals in semitones relative to root for `(scale, voicing)`.
    fn intervals(self, voicing: u32) -> [f32; 4] {
        let base: [f32; 4] = match self {
            Self::Major => [0.0, 4.0, 7.0, 11.0],
            Self::Minor => [0.0, 3.0, 7.0, 10.0],
            Self::Dorian => [0.0, 3.0, 7.0, 9.0],
            Self::Lydian => [0.0, 4.0, 6.0, 11.0],
            Self::Synthwave => [0.0, 7.0, 12.0, 15.0],
            Self::LoFi7th => [0.0, 3.0, 7.0, 14.0],
            Self::Chip8Bit => [0.0, 4.0, 7.0, 12.0],
        };
        match voicing {
            0 => [base[0], base[1], base[2], base[0] + 12.0],       // Triad + Oct
            1 => base,                                              // Seventh / Mode
            2 => [base[0], base[1], base[3], base[2] + 7.0],        // Ninth / Extended
            _ => [base[0] - 12.0, base[2], base[1] + 12.0, base[3] + 12.0], // Open Spread
        }
    }
}

/// Switchable synth tone for `SympChordRunEngine`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChordTone {
    WarmAnalog = 0,
    CrystalBell = 1,
    Retro8Bit = 2,
    LushPad = 3,
}

impl ChordTone {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::WarmAnalog,
            1 => Self::CrystalBell,
            2 => Self::Retro8Bit,
            _ => Self::LushPad,
        }
    }
}

pub const CHORD_RUN_PARAM_SPECS: [ParamSpec; CHORD_RUN_PARAM_COUNT] = [
    ParamSpec::new(0, "Scale Mode", "Harmony", 0.0, 6.0, 0.0, "", true),
    ParamSpec::new(1, "Synth Tone", "Tone", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(2, "Voicing", "Harmony", 0.0, 3.0, 1.0, "", true),
    ParamSpec::new(3, "Arp Mode", "Runner", 0.0, 5.0, 1.0, "", true),
    ParamSpec::new(4, "Tempo BPM", "Runner", 60.0, 180.0, 118.0, "BPM", false),
    ParamSpec::new(5, "Arp Rate", "Runner", 0.0, 2.0, 1.0, "", true),
    ParamSpec::new(6, "Strum", "Harmony", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(7, "Gate", "Runner", 0.15, 1.0, 0.65, "", false),
    ParamSpec::new(8, "Filter Cutoff", "Filter", 150.0, 16000.0, 4800.0, "Hz", false),
    ParamSpec::new(9, "Filter Res", "Filter", 0.5, 8.0, 1.3, "Q", false),
    ParamSpec::new(10, "Attack", "Env", 0.002, 1.5, 0.015, "s", false),
    ParamSpec::new(11, "Release", "Env", 0.03, 3.5, 0.45, "s", false),
    ParamSpec::new(12, "Chorus Mix", "FX", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(13, "Delay Mix", "FX", 0.0, 1.0, 0.32, "", false),
    ParamSpec::new(14, "Reverb Mix", "FX", 0.0, 1.0, 0.36, "", false),
    ParamSpec::new(15, "Master Gain", "Out", 0.0, 1.0, 0.82, "", false),
];

#[derive(Debug, Clone, Copy)]
pub struct ChordRunPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub params: [f32; CHORD_RUN_PARAM_COUNT],
}

pub const CHORD_RUN_PRESETS: [ChordRunPreset; CHORD_RUN_PRESET_COUNT] = [
    ChordRunPreset {
        name: "Neon Highway Run",
        category: "Synthwave",
        params: [4.0, 0.0, 1.0, 1.0, 120.0, 2.0, 0.12, 0.58, 5200.0, 1.8, 0.006, 0.38, 0.44, 0.38, 0.36, 0.82],
    },
    ChordRunPreset {
        name: "Lo-Fi Rainy Sevenths",
        category: "Lo-Fi",
        params: [5.0, 3.0, 1.0, 0.0, 84.0, 1.0, 0.58, 0.85, 2400.0, 1.1, 0.035, 0.95, 0.48, 0.28, 0.48, 0.84],
    },
    ChordRunPreset {
        name: "Pixel Arcade Runner",
        category: "Chiptune",
        params: [6.0, 2.0, 0.0, 3.0, 144.0, 2.0, 0.0, 0.52, 9800.0, 0.9, 0.002, 0.18, 0.12, 0.26, 0.22, 0.80],
    },
    ChordRunPreset {
        name: "Lydian Skyward Arp",
        category: "Arpeggio",
        params: [3.0, 1.0, 2.0, 1.0, 126.0, 2.0, 0.10, 0.62, 8600.0, 1.2, 0.004, 0.72, 0.36, 0.44, 0.48, 0.82],
    },
    ChordRunPreset {
        name: "Sunset Synthwave Drive",
        category: "Synthwave",
        params: [4.0, 0.0, 3.0, 5.0, 114.0, 1.0, 0.18, 0.68, 4400.0, 2.1, 0.008, 0.42, 0.52, 0.34, 0.40, 0.82],
    },
    ChordRunPreset {
        name: "Crystal Bell Cascade",
        category: "Bells",
        params: [0.0, 1.0, 2.0, 2.0, 108.0, 2.0, 0.15, 0.70, 11200.0, 0.9, 0.003, 0.90, 0.40, 0.46, 0.52, 0.80],
    },
    ChordRunPreset {
        name: "Dorian Midnight Chords",
        category: "Deep Chords",
        params: [2.0, 3.0, 1.0, 0.0, 96.0, 0.0, 0.42, 0.92, 3100.0, 1.4, 0.12, 1.40, 0.56, 0.30, 0.50, 0.84],
    },
    ChordRunPreset {
        name: "Velvet Pad Horizon",
        category: "Pad",
        params: [3.0, 3.0, 3.0, 0.0, 90.0, 0.0, 0.35, 0.95, 3600.0, 1.0, 0.32, 1.85, 0.62, 0.34, 0.56, 0.82],
    },
    ChordRunPreset {
        name: "Chip Hero Fanfare",
        category: "Chiptune",
        params: [6.0, 2.0, 1.0, 1.0, 152.0, 2.0, 0.0, 0.48, 12000.0, 0.8, 0.002, 0.14, 0.10, 0.22, 0.18, 0.80],
    },
    ChordRunPreset {
        name: "Dreamy Ninths Strum",
        category: "Ambient",
        params: [5.0, 1.0, 2.0, 0.0, 88.0, 1.0, 0.72, 0.88, 6200.0, 1.1, 0.012, 1.25, 0.48, 0.40, 0.54, 0.82],
    },
    ChordRunPreset {
        name: "Pulse Bassline Runner",
        category: "Electronic",
        params: [1.0, 0.0, 0.0, 5.0, 128.0, 2.0, 0.05, 0.45, 2900.0, 2.6, 0.004, 0.26, 0.28, 0.32, 0.28, 0.82],
    },
    ChordRunPreset {
        name: "Starlight Pluck Sequence",
        category: "Generative",
        params: [0.0, 1.0, 3.0, 4.0, 116.0, 2.0, 0.08, 0.55, 9400.0, 1.3, 0.003, 0.65, 0.38, 0.48, 0.46, 0.82],
    },
];

#[derive(Debug, Clone, Copy)]
struct ChordVoice {
    phase_a: f32,
    phase_b: f32,
    osc: PolyBlepOsc,
    env: AdsrEnv,
    midi: f32,
    strum_delay_samps: u32,
    pending_trig: bool,
}

impl ChordVoice {
    const fn new() -> Self {
        Self {
            phase_a: 0.0,
            phase_b: 0.0,
            osc: PolyBlepOsc::new(),
            env: AdsrEnv::new(),
            midi: 60.0,
            strum_delay_samps: 0,
            pending_trig: false,
        }
    }
}

pub struct SympChordRunEngine {
    sr: f32,
    params: [f32; CHORD_RUN_PARAM_COUNT],
    smooth: [Smoother; CHORD_RUN_PARAM_COUNT],
    voices: [ChordVoice; 4],
    held_note: Option<u8>,
    velocity: f32,
    pitch_bend_st: f32,
    // Arp clock
    arp_phase: f32,
    arp_step: usize,
    arp_dir: i32,
    arp_gate_open: bool,
    // Filters & FX
    svf_l: CytomicSvf,
    svf_r: CytomicSvf,
    chorus: StereoChorus,
    delay: StereoDelay,
    reverb: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    rng: DetRng,
}

impl SympChordRunEngine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut params = [0.0; CHORD_RUN_PARAM_COUNT];
        let mut smooth = [Smoother::new(0.0, 12.0, sr); CHORD_RUN_PARAM_COUNT];
        for i in 0..CHORD_RUN_PARAM_COUNT {
            params[i] = CHORD_RUN_PARAM_SPECS[i].default;
            smooth[i] = Smoother::new(params[i], 12.0, sr);
        }
        let mut eng = Self {
            sr,
            params,
            smooth,
            voices: [ChordVoice::new(); 4],
            held_note: None,
            velocity: 0.85,
            pitch_bend_st: 0.0,
            arp_phase: 0.0,
            arp_step: 0,
            arp_dir: 1,
            arp_gate_open: false,
            svf_l: CytomicSvf::new(),
            svf_r: CytomicSvf::new(),
            chorus: StereoChorus::new(),
            delay: StereoDelay::new(),
            reverb: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
            rng: DetRng::new(0xC404_D400_2026_5191),
        };
        eng.load_preset(0);
        eng
    }

    fn trigger_chord(&mut self, root_note: u8, velocity: f32) {
        self.held_note = Some(root_note);
        self.velocity = velocity.clamp(0.1, 1.0);
        let scale = ChordScale::from_u32(self.params[0].round() as u32);
        let voicing = self.params[2].round() as u32;
        let arp_mode = self.params[3].round() as u32;
        let strum_s = self.params[6] * 0.065;
        let intervals = scale.intervals(voicing);

        self.arp_phase = 0.0;
        self.arp_step = 0;
        self.arp_dir = 1;
        self.arp_gate_open = true;

        for (k, v) in self.voices.iter_mut().enumerate() {
            v.midi = (root_note as f32 + intervals[k]).clamp(24.0, 108.0);
            if arp_mode == 0 || arp_mode == 5 {
                let d_samps = (strum_s * k as f32 * self.sr) as u32;
                if d_samps == 0 {
                    v.env.trigger();
                    v.pending_trig = false;
                } else {
                    v.strum_delay_samps = d_samps;
                    v.pending_trig = true;
                }
            } else {
                v.pending_trig = false;
                if k == 0 {
                    v.env.trigger();
                } else {
                    v.env.release();
                }
            }
        }
    }

    fn handle_event(&mut self, ev: SympEventKind) {
        match ev {
            SympEventKind::NoteOn { note, velocity } => {
                self.trigger_chord(note, velocity);
            }
            SympEventKind::NoteOff { note } => {
                if self.held_note == Some(note) {
                    self.held_note = None;
                    for v in &mut self.voices {
                        v.pending_trig = false;
                        v.env.release();
                    }
                }
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_st = semitones.clamp(-12.0, 12.0);
            }
            _ => {}
        }
    }
}

impl SympInstrument for SympChordRunEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.chord_run"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Arpeggia"
    }

    fn category(&self) -> &'static str {
        "Generative"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &CHORD_RUN_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < CHORD_RUN_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < CHORD_RUN_PARAM_COUNT {
            let clamped = CHORD_RUN_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = clamped;
            self.smooth[idx].set_target(clamped);
        }
    }

    fn preset_count(&self) -> usize {
        CHORD_RUN_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(CHORD_RUN_PRESET_COUNT - 1);
        PresetMeta {
            index: idx,
            name: CHORD_RUN_PRESETS[idx].name,
            category: CHORD_RUN_PRESETS[idx].category,
            author: "Project SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(CHORD_RUN_PRESET_COUNT - 1);
        let p = &CHORD_RUN_PRESETS[idx];
        for i in 0..CHORD_RUN_PARAM_COUNT {
            let v = CHORD_RUN_PARAM_SPECS[i].clamp(p.params[i]);
            self.params[i] = v;
            self.smooth[i].reset(v);
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        for s in &mut self.smooth {
            s.set_time_ms(12.0, self.sr);
        }
        self.reverb.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 16.0);
        self.dc_r.set_sample_rate(self.sr, 16.0);
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            *v = ChordVoice::new();
        }
        self.held_note = None;
        self.velocity = 0.85;
        self.pitch_bend_st = 0.0;
        self.arp_phase = 0.0;
        self.arp_step = 0;
        self.arp_dir = 1;
        self.arp_gate_open = false;
        self.svf_l.clear();
        self.svf_r.clear();
        self.chorus.clear();
        self.delay.clear();
        self.reverb.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.rng = DetRng::new(0xC404_D400_2026_5191);
        for i in 0..CHORD_RUN_PARAM_COUNT {
            self.smooth[i].reset(self.params[i]);
        }
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;
        let sr = self.sr;

        for i in 0..n {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let tone = ChordTone::from_u32(self.params[1].round() as u32);
            let arp_mode = self.params[3].round() as u32;
            let bpm = self.params[4].clamp(60.0, 180.0);
            let rate_idx = self.params[5].round() as u32;
            let gate = self.params[7].clamp(0.15, 1.0);
            let cutoff = self.smooth[8].next();
            let res = self.smooth[9].next();
            let atk = self.params[10];
            let rel = self.params[11];
            let ch_mix = self.smooth[12].next();
            let del_mix = self.smooth[13].next();
            let rev_mix = self.smooth[14].next();
            let master = self.smooth[15].next();

            // Advance strum timers
            for v in &mut self.voices {
                if v.pending_trig {
                    if v.strum_delay_samps == 0 {
                        v.pending_trig = false;
                        v.env.trigger();
                    } else {
                        v.strum_delay_samps -= 1;
                    }
                }
            }

            // Advance Arp / Pulse clock when a note is held
            if self.held_note.is_some() && arp_mode > 0 {
                let div = match rate_idx {
                    0 => 1.0, // 1/4
                    1 => 2.0, // 1/8
                    _ => 4.0, // 1/16
                };
                let steps_per_sec = (bpm / 60.0) * div;
                self.arp_phase += steps_per_sec / sr;

                if self.arp_gate_open && self.arp_phase >= gate {
                    self.arp_gate_open = false;
                    if arp_mode == 5 {
                        for v in &mut self.voices {
                            v.env.release();
                        }
                    } else {
                        self.voices[self.arp_step & 3].env.release();
                    }
                }

                if self.arp_phase >= 1.0 {
                    self.arp_phase -= 1.0;
                    self.arp_gate_open = true;
                    match arp_mode {
                        1 => {
                            self.arp_step = (self.arp_step + 1) & 3;
                            self.voices[self.arp_step].env.trigger();
                        }
                        2 => {
                            self.arp_step = (self.arp_step + 3) & 3;
                            self.voices[self.arp_step].env.trigger();
                        }
                        3 => {
                            let next = self.arp_step as i32 + self.arp_dir;
                            if next >= 3 {
                                self.arp_step = 3;
                                self.arp_dir = -1;
                            } else if next <= 0 {
                                self.arp_step = 0;
                                self.arp_dir = 1;
                            } else {
                                self.arp_step = next as usize;
                            }
                            self.voices[self.arp_step].env.trigger();
                        }
                        4 => {
                            self.arp_step = (self.rng.next_u32() as usize) & 3;
                            self.voices[self.arp_step].env.trigger();
                        }
                        _ => {
                            // Pulse: retrigger all 4 chord voices rhythmically
                            for v in &mut self.voices {
                                v.env.trigger();
                            }
                        }
                    }
                }
            }

            const VOICE_PANS: [f32; 4] = [-0.55, -0.18, 0.18, 0.55];
            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;

            for (vi, v) in self.voices.iter_mut().enumerate() {
                let env = v.env.next(atk, 0.28, 0.72, rel, sr);
                if env <= 1e-5 {
                    continue;
                }
                let f0 = midi_note_to_hz(v.midi + self.pitch_bend_st).clamp(24.0, sr * 0.44);
                let s = match tone {
                    ChordTone::WarmAnalog => {
                        v.phase_a = (v.phase_a + f0 / sr) % 1.0;
                        v.phase_b = (v.phase_b + (f0 * 1.0055) / sr) % 1.0;
                        let saw1 = v.phase_a * 2.0 - 1.0;
                        let saw2 = v.phase_b * 2.0 - 1.0;
                        let sub = (v.phase_a * PI).sin();
                        0.42 * saw1 + 0.42 * saw2 + 0.24 * sub
                    }
                    ChordTone::CrystalBell => {
                        v.phase_a = (v.phase_a + f0 / sr) % 1.0;
                        v.phase_b = (v.phase_b + (f0 * 3.0).min(sr * 0.46) / sr) % 1.0;
                        let idx = 0.8 + 2.0 * env;
                        (v.phase_a * TAU + idx * (v.phase_b * TAU).sin()).sin()
                    }
                    ChordTone::Retro8Bit => {
                        let sq = v.osc.next_square(f0, sr);
                        v.phase_b = (v.phase_b + (f0 * 0.5) / sr) % 1.0;
                        let tri = 4.0 * (v.phase_b - 0.5).abs() - 1.0;
                        // 4-bit stepped triangle quantization
                        let q_tri = (tri * 7.5).round() / 7.5;
                        0.58 * sq + 0.42 * q_tri
                    }
                    ChordTone::LushPad => {
                        v.phase_a = (v.phase_a + (f0 * 0.996) / sr) % 1.0;
                        v.phase_b = (v.phase_b + (f0 * 1.004) / sr) % 1.0;
                        let s1 = v.phase_a * 2.0 - 1.0;
                        let s2 = v.phase_b * 2.0 - 1.0;
                        let s3 = (v.phase_a * TAU).sin();
                        0.36 * s1 + 0.36 * s2 + 0.36 * s3
                    }
                };

                let (pl, pr) = pan_gains(VOICE_PANS[vi]);
                let amp = env * self.velocity * 0.30;
                sum_l += s * amp * pl;
                sum_r += s * amp * pr;
            }

            let fl = self.svf_l.process(sum_l, cutoff, res, SvfMode::Lp24, sr);
            let fr = self.svf_r.process(sum_r, cutoff, res, SvfMode::Lp24, sr);

            let (chl, chr) = self.chorus.process(fl, fr, 0.55, 2.4, sr);
            let c_l = fl * (1.0 - 0.4 * ch_mix) + chl * ch_mix * 0.7;
            let c_r = fr * (1.0 - 0.4 * ch_mix) + chr * ch_mix * 0.7;

            let beat_s = (60.0 / bpm) * 0.75; // Dotted-eighth groove echo
            let (dl, dr) = self.delay.process(c_l, c_r, beat_s.clamp(0.08, 0.65), 0.44, 0.38, 0.45, 0.8, sr);
            let d_l = c_l * (1.0 - 0.35 * del_mix) + dl * del_mix * 0.8;
            let d_r = c_r * (1.0 - 0.35 * del_mix) + dr * del_mix * 0.8;

            let (rl, rr) = self.reverb.process(d_l, d_r, 0.72, 0.42);
            let mix_l = d_l * (1.0 - 0.35 * rev_mix) + rl * rev_mix * 0.85;
            let mix_r = d_r * (1.0 - 0.35 * rev_mix) + rr * rev_mix * 0.85;

            out_l[i] = soft_limit(self.dc_l.process(mix_l) * master);
            out_r[i] = soft_limit(self.dc_r.process(mix_r) * master);
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// ENGINE 5: SympDigital990Engine ("org.symp.digital990", "SYMP Crystal-4")
// ============================================================================

pub const DIGITAL990_MAX_VOICES: usize = 8;
pub const DIGITAL990_PARAM_COUNT: usize = 18;
pub const DIGITAL990_PRESET_COUNT: usize = 12;

pub const DIGITAL990_PARAM_SPECS: [ParamSpec; DIGITAL990_PARAM_COUNT] = [
    ParamSpec::new(0, "Tone A Body", "Tones", 0.0, 1.0, 0.75, "", false),
    ParamSpec::new(1, "Tone B Bell", "Tones", 0.0, 1.0, 0.58, "", false),
    ParamSpec::new(2, "Tone C Attack", "Tones", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(3, "Tone D Pad", "Tones", 0.0, 1.0, 0.60, "", false),
    ParamSpec::new(4, "Bell Ratio", "Tones", 0.5, 7.0, 2.0, "x", false),
    ParamSpec::new(5, "Ring Mod", "Structure", 0.0, 1.0, 0.22, "", false),
    ParamSpec::new(6, "Detune", "Tones", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(7, "TVF Cutoff", "TVF", 120.0, 18000.0, 6800.0, "Hz", false),
    ParamSpec::new(8, "TVF Res", "TVF", 0.5, 9.0, 1.5, "Q", false),
    ParamSpec::new(9, "TVF Env Depth", "TVF", 0.0, 1.0, 0.48, "", false),
    ParamSpec::new(10, "Attack", "TVA", 0.002, 2.5, 0.014, "s", false),
    ParamSpec::new(11, "Decay", "TVA", 0.02, 3.0, 0.55, "s", false),
    ParamSpec::new(12, "Sustain", "TVA", 0.0, 1.0, 0.70, "", false),
    ParamSpec::new(13, "Release", "TVA", 0.03, 4.5, 0.85, "s", false),
    ParamSpec::new(14, "LFO Shimmer", "Mod", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(15, "Chorus Mix", "FX", 0.0, 1.0, 0.46, "", false),
    ParamSpec::new(16, "Reverb Mix", "FX", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(17, "Master Gain", "Out", 0.0, 1.0, 0.82, "", false),
];

#[derive(Debug, Clone, Copy)]
pub struct Digital990Preset {
    pub name: &'static str,
    pub category: &'static str,
    pub params: [f32; DIGITAL990_PARAM_COUNT],
}

pub const DIGITAL990_PRESETS: [Digital990Preset; DIGITAL990_PRESET_COUNT] = [
    Digital990Preset {
        name: "Crystal Fantasia 990",
        category: "Digital Poly",
        params: [0.68, 0.72, 0.55, 0.74, 2.0, 0.24, 0.42, 8200.0, 1.6, 0.52, 0.012, 0.72, 0.72, 1.25, 0.30, 0.52, 0.48, 0.82],
    },
    Digital990Preset {
        name: "Glassy Tine Stack",
        category: "Keys",
        params: [0.55, 0.84, 0.64, 0.36, 3.0, 0.18, 0.24, 9600.0, 1.2, 0.60, 0.004, 0.65, 0.45, 0.75, 0.22, 0.48, 0.38, 0.84],
    },
    Digital990Preset {
        name: "90s Digital Choir",
        category: "Choir Pad",
        params: [0.44, 0.28, 0.32, 0.95, 1.5, 0.10, 0.58, 4600.0, 1.4, 0.32, 0.32, 0.80, 0.88, 1.65, 0.36, 0.62, 0.54, 0.82],
    },
    Digital990Preset {
        name: "Metallic Bell Chimes",
        category: "Bells",
        params: [0.30, 0.94, 0.78, 0.22, 3.5, 0.46, 0.18, 12500.0, 1.3, 0.55, 0.002, 1.10, 0.28, 1.45, 0.20, 0.36, 0.50, 0.80],
    },
    Digital990Preset {
        name: "Cinematic String Layer",
        category: "Strings",
        params: [0.80, 0.20, 0.24, 0.90, 2.0, 0.06, 0.64, 5400.0, 1.1, 0.36, 0.28, 0.90, 0.86, 1.55, 0.34, 0.66, 0.52, 0.82],
    },
    Digital990Preset {
        name: "Ring-Mod Starlight",
        category: "Sparkle",
        params: [0.64, 0.78, 0.50, 0.54, 4.5, 0.68, 0.38, 10800.0, 2.2, 0.64, 0.010, 0.68, 0.58, 1.35, 0.44, 0.50, 0.52, 0.80],
    },
    Digital990Preset {
        name: "Velvet Brass Polysynth",
        category: "Brass",
        params: [0.92, 0.34, 0.48, 0.62, 1.0, 0.14, 0.46, 4200.0, 2.4, 0.72, 0.045, 0.48, 0.76, 0.62, 0.26, 0.44, 0.34, 0.82],
    },
    Digital990Preset {
        name: "Breath Chiff Pad",
        category: "Atmosphere",
        params: [0.48, 0.46, 0.82, 0.88, 2.0, 0.15, 0.52, 6800.0, 1.5, 0.42, 0.14, 0.85, 0.82, 1.80, 0.38, 0.58, 0.56, 0.82],
    },
    Digital990Preset {
        name: "Ice Palace Keys",
        category: "Crystalline",
        params: [0.50, 0.88, 0.72, 0.48, 5.0, 0.34, 0.30, 13400.0, 1.8, 0.58, 0.004, 0.75, 0.42, 1.15, 0.28, 0.54, 0.50, 0.80],
    },
    Digital990Preset {
        name: "Warm Analog Hybrid",
        category: "Synth",
        params: [0.90, 0.26, 0.22, 0.76, 1.0, 0.08, 0.48, 3400.0, 2.1, 0.62, 0.018, 0.52, 0.78, 0.72, 0.24, 0.52, 0.36, 0.84],
    },
    Digital990Preset {
        name: "Shimmering Harp Pluck",
        category: "Pluck",
        params: [0.60, 0.74, 0.86, 0.34, 2.5, 0.22, 0.26, 9800.0, 1.3, 0.68, 0.002, 0.46, 0.18, 0.95, 0.18, 0.42, 0.46, 0.82],
    },
    Digital990Preset {
        name: "Deep Horizon Atmos",
        category: "Pad",
        params: [0.66, 0.56, 0.36, 0.96, 1.5, 0.30, 0.68, 4800.0, 1.9, 0.44, 0.45, 1.20, 0.90, 2.40, 0.48, 0.68, 0.60, 0.80],
    },
];

#[derive(Debug, Clone, Copy)]
struct Digital990Voice {
    active: bool,
    note: u8,
    age: u64,
    base_hz: f32,
    velocity: f32,
    pan: f32,
    // 4 tone layer phases
    ph_a: f32,
    ph_b_car: f32,
    ph_b_mod: f32,
    ph_c: f32,
    ph_d1: f32,
    ph_d2: f32,
    trans_env: f32,
    tva_env: AdsrEnv,
    tvf_env: AdsrEnv,
    tvf_l: CytomicSvf,
    tvf_r: CytomicSvf,
}

impl Digital990Voice {
    const fn new() -> Self {
        Self {
            active: false,
            note: 60,
            age: 0,
            base_hz: 261.63,
            velocity: 0.8,
            pan: 0.0,
            ph_a: 0.0,
            ph_b_car: 0.0,
            ph_b_mod: 0.0,
            ph_c: 0.0,
            ph_d1: 0.0,
            ph_d2: 0.0,
            trans_env: 0.0,
            tva_env: AdsrEnv::new(),
            tvf_env: AdsrEnv::new(),
            tvf_l: CytomicSvf::new(),
            tvf_r: CytomicSvf::new(),
        }
    }
}

pub struct SympDigital990Engine {
    sr: f32,
    params: [f32; DIGITAL990_PARAM_COUNT],
    smooth: [Smoother; DIGITAL990_PARAM_COUNT],
    voices: [Digital990Voice; DIGITAL990_MAX_VOICES],
    voice_counter: u64,
    pitch_bend_st: f32,
    lfo_phase: f32,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
    chorus: StereoChorus,
    reverb: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    rng: DetRng,
}

impl SympDigital990Engine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut params = [0.0; DIGITAL990_PARAM_COUNT];
        let mut smooth = [Smoother::new(0.0, 12.0, sr); DIGITAL990_PARAM_COUNT];
        for i in 0..DIGITAL990_PARAM_COUNT {
            params[i] = DIGITAL990_PARAM_SPECS[i].default;
            smooth[i] = Smoother::new(params[i], 12.0, sr);
        }
        let mut eng = Self {
            sr,
            params,
            smooth,
            voices: [Digital990Voice::new(); DIGITAL990_MAX_VOICES],
            voice_counter: 0,
            pitch_bend_st: 0.0,
            lfo_phase: 0.0,
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
            chorus: StereoChorus::new(),
            reverb: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
            rng: DetRng::new(0xD161_0990_2026_4411),
        };
        eng.load_preset(0);
        eng
    }

    fn alloc_voice(&mut self, note: u8) -> usize {
        for (i, v) in self.voices.iter().enumerate() {
            if v.active && v.note == note {
                return i;
            }
        }
        for (i, v) in self.voices.iter().enumerate() {
            if !v.active {
                return i;
            }
        }
        let mut oldest = 0usize;
        let mut age = u64::MAX;
        for (i, v) in self.voices.iter().enumerate() {
            if v.age < age {
                age = v.age;
                oldest = i;
            }
        }
        oldest
    }

    fn handle_event(&mut self, ev: SympEventKind) {
        match ev {
            SympEventKind::NoteOn { note, velocity } => {
                self.voice_counter = self.voice_counter.wrapping_add(1);
                let slot = self.alloc_voice(note);
                let v = &mut self.voices[slot];
                v.active = true;
                v.note = note;
                v.age = self.voice_counter;
                v.base_hz = midi_note_to_hz(note as f32).clamp(24.0, 4800.0);
                v.velocity = velocity.clamp(0.1, 1.0);
                v.pan = ((note as f32 - 60.0) / 40.0).clamp(-0.65, 0.65);
                v.trans_env = 1.0;
                v.tva_env.trigger();
                v.tvf_env.trigger();
            }
            SympEventKind::NoteOff { note } => {
                for v in &mut self.voices {
                    if v.active && v.note == note {
                        v.tva_env.release();
                        v.tvf_env.release();
                    }
                }
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_st = semitones.clamp(-12.0, 12.0);
            }
            _ => {}
        }
    }
}

impl SympInstrument for SympDigital990Engine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.digital990"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Crystal-4"
    }

    fn category(&self) -> &'static str {
        "Digital Poly"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &DIGITAL990_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < DIGITAL990_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < DIGITAL990_PARAM_COUNT {
            let clamped = DIGITAL990_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = clamped;
            self.smooth[idx].set_target(clamped);
        }
    }

    fn preset_count(&self) -> usize {
        DIGITAL990_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(DIGITAL990_PRESET_COUNT - 1);
        PresetMeta {
            index: idx,
            name: DIGITAL990_PRESETS[idx].name,
            category: DIGITAL990_PRESETS[idx].category,
            author: "Project SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(DIGITAL990_PRESET_COUNT - 1);
        let p = &DIGITAL990_PRESETS[idx];
        for i in 0..DIGITAL990_PARAM_COUNT {
            let v = DIGITAL990_PARAM_SPECS[i].clamp(p.params[i]);
            self.params[i] = v;
            self.smooth[i].reset(v);
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        for s in &mut self.smooth {
            s.set_time_ms(12.0, self.sr);
        }
        self.reverb.set_sample_rate(self.sr);
        self.dc_l.set_sample_rate(self.sr, 16.0);
        self.dc_r.set_sample_rate(self.sr, 16.0);
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            *v = Digital990Voice::new();
        }
        self.voice_counter = 0;
        self.pitch_bend_st = 0.0;
        self.lfo_phase = 0.0;
        self.sat_l.clear();
        self.sat_r.clear();
        self.chorus.clear();
        self.reverb.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.rng = DetRng::new(0xD161_0990_2026_4411);
        for i in 0..DIGITAL990_PARAM_COUNT {
            self.smooth[i].reset(self.params[i]);
        }
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;
        let sr = self.sr;

        for i in 0..n {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let lvl_a = self.smooth[0].next();
            let lvl_b = self.smooth[1].next();
            let lvl_c = self.smooth[2].next();
            let lvl_d = self.smooth[3].next();
            let bell_ratio = self.smooth[4].next();
            let ring_mod = self.smooth[5].next();
            let detune = self.smooth[6].next();
            let cutoff = self.smooth[7].next();
            let res = self.smooth[8].next();
            let tvf_env_amt = self.smooth[9].next();
            let atk = self.params[10];
            let dec = self.params[11];
            let sus = self.params[12];
            let rel = self.params[13];
            let shimmer = self.smooth[14].next();
            let ch_mix = self.smooth[15].next();
            let rev_mix = self.smooth[16].next();
            let master = self.smooth[17].next();

            self.lfo_phase += 4.6 / sr;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }
            let lfo = (self.lfo_phase * TAU).sin();
            let vib_mul = 2.0_f32.powf((self.pitch_bend_st + lfo * shimmer * 0.16) / 12.0);
            let trans_decay = (-1.0 / (0.022 * sr)).exp();

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                let tva = v.tva_env.next(atk, dec, sus, rel, sr);
                let tvf_e = v.tvf_env.next((atk * 0.6).max(0.002), dec * 0.85, sus * 0.5, rel, sr);
                if !v.tva_env.is_active() {
                    v.active = false;
                    continue;
                }

                let f0 = (v.base_hz * vib_mul).clamp(24.0, sr * 0.44);

                // Tone A: Crystalline harmonic body (saw + 2nd harmonic sheen)
                v.ph_a = (v.ph_a + f0 / sr) % 1.0;
                let tone_a = 0.65 * (v.ph_a * 2.0 - 1.0) + 0.35 * (v.ph_a * TAU * 2.0).sin();

                // Tone B: 2-op FM crystalline bell/tine
                v.ph_b_car = (v.ph_b_car + f0 / sr) % 1.0;
                v.ph_b_mod = (v.ph_b_mod + (f0 * bell_ratio).min(sr * 0.46) / sr) % 1.0;
                let fm_idx = 0.6 + 2.2 * tvf_e;
                let tone_b = (v.ph_b_car * TAU + fm_idx * (v.ph_b_mod * TAU).sin()).sin();

                // Ring / Cross-Mod sparkle between Tone A & Tone B
                let ring = tone_a * tone_b;

                // Tone C: Fast glassy/chiff transient attack burst
                let tone_c = if v.trans_env > 1e-4 {
                    v.ph_c = (v.ph_c + (f0 * 4.03).min(sr * 0.46) / sr) % 1.0;
                    let ping = (v.ph_c * TAU).sin();
                    let chiff = self.rng.next_bipolar() * 0.45;
                    let out = (ping * 0.65 + chiff) * v.trans_env;
                    v.trans_env *= trans_decay;
                    out
                } else {
                    0.0
                };

                // Tone D: Lush detuned stereo pad / choir layer
                let det_mul = 1.0 + detune * 0.011;
                v.ph_d1 = (v.ph_d1 + (f0 * det_mul).min(sr * 0.45) / sr) % 1.0;
                v.ph_d2 = (v.ph_d2 + (f0 / det_mul).clamp(20.0, sr * 0.45) / sr) % 1.0;
                let pad_l = 0.5 * (v.ph_d1 * TAU).sin() + 0.3 * (v.ph_d1 * 2.0 - 1.0);
                let pad_r = 0.5 * (v.ph_d2 * TAU).sin() + 0.3 * (v.ph_d2 * 2.0 - 1.0);

                let core_mono = tone_a * lvl_a * 0.42
                    + tone_b * lvl_b * 0.40
                    + ring * ring_mod * 0.35
                    + tone_c * lvl_c * 0.55;

                let (pl, pr) = pan_gains(v.pan);
                let in_l = core_mono * pl + pad_l * lvl_d * 0.42;
                let in_r = core_mono * pr + pad_r * lvl_d * 0.42;

                // Bright 90s resonant TVF with envelope + shimmer + key-track
                let key_track = ((v.note as f32 - 60.0) / 36.0).clamp(-1.0, 1.5);
                let fc = (cutoff
                    * (1.0 + tvf_env_amt * 2.2 * tvf_e)
                    * 2.0_f32.powf(key_track * 0.35 + lfo * shimmer * 0.12))
                .clamp(80.0, sr * 0.44);

                let fl = v.tvf_l.process(in_l, fc, res, SvfMode::Lp24, sr);
                let fr = v.tvf_r.process(in_r, fc, res, SvfMode::Lp24, sr);

                let amp = tva * v.velocity * 0.42;
                sum_l += fl * amp;
                sum_r += fr * amp;
            }

            let sl = self.sat_l.process(sum_l);
            let sr_s = self.sat_r.process(sum_r);

            let (chl, chr) = self.chorus.process(sl, sr_s, 0.62, 2.8, sr);
            let c_l = sl * (1.0 - 0.38 * ch_mix) + chl * ch_mix * 0.72;
            let c_r = sr_s * (1.0 - 0.38 * ch_mix) + chr * ch_mix * 0.72;

            let (rl, rr) = self.reverb.process(c_l, c_r, 0.78, 0.36);
            let mix_l = c_l * (1.0 - 0.38 * rev_mix) + rl * rev_mix * 0.85;
            let mix_r = c_r * (1.0 - 0.38 * rev_mix) + rr * rev_mix * 0.85;

            out_l[i] = soft_limit(self.dc_l.process(mix_l) * master);
            out_r[i] = soft_limit(self.dc_r.process(mix_r) * master);
        }

        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ============================================================================
// Comprehensive Verification Test Suite
// ============================================================================

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::{vec};
    use super::*;

    const FORBIDDEN_TRADEMARKS: &[&str] = &[
        "vhikk",
        "mutable",
        "clouds",
        "roland",
        "jd-990",
        "jd-800",
        "swtd",
        "arturia",
        "yamaha",
        "dreadbox",
        "typhon",
        "walrus",
        "forge",
        "salamander",
        "oberheim",
    ];

    fn check_trademark_free(s: &str, ctx: &str) {
        let lower = s.to_ascii_lowercase();
        for bad in FORBIDDEN_TRADEMARKS {
            assert!(
                !lower.contains(bad),
                "Forbidden trademark '{}' found in {} ('{}')",
                bad,
                ctx,
                s
            );
        }
    }

    fn verify_engine<E: SympInstrument>(
        mut make: impl FnMut(f32) -> E,
        expected_id: &str,
        expected_name: &str,
        expected_cat: &str,
    ) {
        let mut eng = make(48_000.0);
        assert_eq!(eng.instrument_id(), expected_id);
        assert_eq!(eng.display_name(), expected_name);
        assert_eq!(eng.category(), expected_cat);

        // Trademark check on identity
        check_trademark_free(eng.instrument_id(), "instrument_id");
        check_trademark_free(eng.display_name(), "display_name");
        check_trademark_free(eng.category(), "category");

        // Parameter specs >= 14 and round-trip cleanly
        let specs = eng.param_specs();
        assert!(
            specs.len() >= 14,
            "{} must have >= 14 params, got {}",
            expected_name,
            specs.len()
        );
        for spec in specs {
            check_trademark_free(spec.name, "param name");
            check_trademark_free(spec.group, "param group");
            let mid = spec.clamp(0.5 * (spec.min + spec.max));
            eng.set_param(spec.id, mid);
            let got = eng.get_param(spec.id);
            assert!(
                (got - mid).abs() < 1e-4,
                "{} param {} ({}) failed round-trip: set {}, got {}",
                expected_name,
                spec.id,
                spec.name,
                mid,
                got
            );
            // Clamping out-of-range values
            eng.set_param(spec.id, spec.max + 100.0);
            assert!((eng.get_param(spec.id) - spec.max).abs() < 1e-4);
            eng.set_param(spec.id, spec.min - 100.0);
            assert!((eng.get_param(spec.id) - spec.min).abs() < 1e-4);
        }

        // Preset bank >= 12 presets
        let pcount = eng.preset_count();
        assert!(
            pcount >= 12,
            "{} must have >= 12 presets, got {}",
            expected_name,
            pcount
        );

        let note_events = [
            SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: 60,
                    velocity: 0.85,
                },
            },
            SympEvent {
                sample_offset: 256,
                kind: SympEventKind::NoteOn {
                    note: 64,
                    velocity: 0.78,
                },
            },
        ];

        // Test every preset at 48 kHz and 96 kHz
        for &sr in &[48_000.0_f32, 96_000.0_f32] {
            eng.set_sample_rate(sr);
            let block_len = if sr > 60_000.0 { 4096 } else { 2048 };
            let mut l = vec![0.0_f32; block_len];
            let mut r = vec![0.0_f32; block_len];

            for p in 0..pcount {
                let meta = eng.preset_meta(p);
                assert_eq!(meta.index, p);
                check_trademark_free(meta.name, "preset name");
                check_trademark_free(meta.category, "preset category");
                check_trademark_free(meta.author, "preset author");

                eng.load_preset(p);
                eng.reset();
                eng.process(&note_events, &mut l, &mut r);
                // Render a second block to let attack/reverb/grains bloom
                let mut l2 = vec![0.0_f32; block_len];
                let mut r2 = vec![0.0_f32; block_len];
                eng.process(&[], &mut l2, &mut r2);

                let mut peak = 0.0_f32;
                let mut rms_acc = 0.0_f32;
                for (&sl, &sr_s) in l.iter().chain(l2.iter()).zip(r.iter().chain(r2.iter())) {
                    assert!(
                        sl.is_finite() && sr_s.is_finite(),
                        "{} preset {} '{}' produced NaN/Inf at {} Hz",
                        expected_name,
                        p,
                        meta.name,
                        sr
                    );
                    peak = peak.max(sl.abs()).max(sr_s.abs());
                    rms_acc += sl * sl + sr_s * sr_s;
                }
                let rms = (rms_acc / (4.0 * block_len as f32)).sqrt();
                assert!(
                    peak <= 1.0,
                    "{} preset {} '{}' exceeded peak 1.0: {} at {} Hz",
                    expected_name,
                    p,
                    meta.name,
                    peak,
                    sr
                );
                assert!(
                    rms > 1e-4,
                    "{} preset {} '{}' was silent (rms={}) at {} Hz",
                    expected_name,
                    p,
                    meta.name,
                    rms,
                    sr
                );
            }
        }

        // Bit-determinism across replays and after reset()
        let mut a = make(48_000.0);
        let mut b = make(48_000.0);
        a.load_preset(3);
        b.load_preset(3);
        a.reset();
        b.reset();

        let mut al = vec![0.0_f32; 2048];
        let mut ar = vec![0.0_f32; 2048];
        let mut bl = vec![0.0_f32; 2048];
        let mut br = vec![0.0_f32; 2048];
        a.process(&note_events, &mut al, &mut ar);
        b.process(&note_events, &mut bl, &mut br);
        assert_eq!(al, bl, "{} left channel not bit-deterministic", expected_name);
        assert_eq!(ar, br, "{} right channel not bit-deterministic", expected_name);

        // Replay on `a` after reset() must match bit-for-bit
        a.reset();
        let mut al2 = vec![0.0_f32; 2048];
        let mut ar2 = vec![0.0_f32; 2048];
        a.process(&note_events, &mut al2, &mut ar2);
        assert_eq!(al, al2, "{} left channel not deterministic after reset()", expected_name);
        assert_eq!(ar, ar2, "{} right channel not deterministic after reset()", expected_name);
    }

    #[test]
    fn test_void_drone_engine() {
        verify_engine(
            SympVoidDroneEngine::new,
            "org.symp.void_drone",
            "SYMP Abyss",
            "Spectral",
        );
    }

    #[test]
    fn test_grain_piano_engine() {
        verify_engine(
            SympGrainPianoEngine::new,
            "org.symp.grain_piano",
            "SYMP ShimmerGrand",
            "Hybrid Keys",
        );
    }

    #[test]
    fn test_monsoon_engine() {
        verify_engine(
            SympMonsoonEngine::new,
            "org.symp.monsoon",
            "SYMP Mist",
            "Granular",
        );
    }

    #[test]
    fn test_chord_run_engine() {
        verify_engine(
            SympChordRunEngine::new,
            "org.symp.chord_run",
            "SYMP Arpeggia",
            "Generative",
        );
    }

    #[test]
    fn test_digital990_engine() {
        verify_engine(
            SympDigital990Engine::new,
            "org.symp.digital990",
            "SYMP Crystal-4",
            "Digital Poly",
        );
    }

    #[test]
    fn test_total_preset_count_at_least_60() {
        let total = VOID_DRONE_PRESET_COUNT
            + GRAIN_PIANO_PRESET_COUNT
            + MONSOON_PRESET_COUNT
            + CHORD_RUN_PRESET_COUNT
            + DIGITAL990_PRESET_COUNT;
        assert!(total >= 60, "Expected >= 60 presets total, got {}", total);
    }
}
