//! SYMP Specialty Synthesizers & Creative Performance FX Suite (Wave 2).
//!
//! Pure-Rust, zero-external-dependency, zero-allocation (in real-time paths),
//! zero-trademark implementations of [`symp_model::SympInstrument`] and
//! [`symp_model::SympEffect`]:
//!
//! 1. [`SympParaphonic4Engine`] (`"org.symp.paraphonic4"`) — 4-oscillator paraphonic
//!    analog synthesizer with Unison/Duo/Quad voice allocation, dual stereo 24 dB
//!    nonlinear ladder filters with stereo cutoff spacing, warm dual-tap stereo BBD
//!    analog delay, and spring-style dispersive reverb.
//! 2. [`SympHydrateEngine`] (`"org.symp.hydrate"`) — Organic micro-texture, water-droplet,
//!    rain, crystal-crackle & resonant bubble/membrane generator with pitch-tracked
//!    droplet resonators, filtered brown/pink/mist noise bed, binaural stereo scatter,
//!    and diffuse octave-shimmer reverb.
//! 3. [`SympSyncopEngine`] (`"org.symp.syncop"`) — Syncopated polyrhythmic Euclidean
//!    groove synthesizer with Bjorklund `K`-in-`N` step trigger engine, rotation, swing,
//!    dual FM/analog pluck voices, resonant 24 dB filter, and tempo-synced ping-pong delay.
//! 4. [`SympRewind`] (`"org.symp.fx.rewind"`) — Real-time Tape Stop, Vinyl Spin-Up,
//!    Stutter-Repeat Slice, and Glitch Reverse Looper backed by a pre-allocated 96,000-sample
//!    stereo circular buffer.
//! 5. [`SympSlideXY`] (`"org.symp.fx.slidexy"`) — Expressive XY Touch-Pad Performance
//!    Multi-FX morphing smoothly across 8 performance programs (`Filter + Delay`,
//!    `Bitcrush + Resonator`, `Grain Stutter + Pitch`, `Flanger + HPF`, `Phaser + Reverb`,
//!    `Lo-Fi Vinyl + Chorus`, `RingMod + Echo`, `Freeze Wash`).

use alloc::{boxed::Box, vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{
    midi_note_to_hz, ParamSpec, PresetMeta, SympEffect, SympEvent, SympEventKind, SympInstrument,
};

use crate::primitives::{Adaa1Tanh, CytomicSvf, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::space::soft_limit;

// ============================================================================
// Shared DSP Utilities (Zero-Allocation, Sample-Rate-Invariant)
// ============================================================================

#[inline]
fn db_to_lin(db: f32) -> f32 {
    10.0_f32.powf(db * 0.05)
}

#[inline]
fn one_pole_coeff(time_ms: f32, sr: f32) -> f32 {
    let samples = (time_ms * 0.001 * sr).max(1.0);
    (-1.0 / samples).exp()
}

#[inline]
fn lp_coeff_hz(fc_hz: f32, sr: f32) -> f32 {
    let fc = fc_hz.clamp(20.0, sr * 0.45);
    (-TAU * fc / sr).exp().clamp(0.0, 0.9999)
}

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

/// 4-point Hermite cubic interpolation over a power-of-two ring buffer.
#[inline]
fn read_hermite_pow2(buf: &[f32], write_idx: usize, delay_samples: f32, mask: usize) -> f32 {
    let max_d = (buf.len() - 4) as f32;
    let d = delay_samples.clamp(2.0, max_d);
    let d_int = d.floor() as usize;
    let t = d - d_int as f32;

    let im1 = write_idx.wrapping_sub(d_int.wrapping_sub(1)) & mask;
    let i0 = write_idx.wrapping_sub(d_int) & mask;
    let i1 = write_idx.wrapping_sub(d_int + 1) & mask;
    let i2 = write_idx.wrapping_sub(d_int + 2) & mask;

    let ym1 = buf[im1];
    let y0 = buf[i0];
    let y1 = buf[i1];
    let y2 = buf[i2];

    let c0 = y0;
    let c1 = 0.5 * (y1 - ym1);
    let c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
    let c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
    ((c3 * t + c2) * t + c1) * t + c0
}

/// Linear interpolation at an arbitrary floating-point index over any-length ring buffer.
#[inline]
fn read_linear_ring(buf: &[f32], pos: f32) -> f32 {
    let len = buf.len();
    let len_f = len as f32;
    let mut p = pos % len_f;
    if p < 0.0 {
        p += len_f;
    }
    let i0 = (p as usize) % len;
    let i1 = (i0 + 1) % len;
    let frac = p - p.floor();
    buf[i0] + frac * (buf[i1] - buf[i0])
}

/// Sample-rate-invariant ADSR envelope generator.
#[derive(Debug, Clone, Copy)]
struct AdsrEnv {
    stage: u8, // 0=Idle, 1=Attack, 2=Decay, 3=Sustain, 4=Release
    level: f32,
}

impl AdsrEnv {
    const fn new() -> Self {
        Self {
            stage: 0,
            level: 0.0,
        }
    }

    fn reset(&mut self) {
        self.stage = 0;
        self.level = 0.0;
    }

    fn gate_on(&mut self) {
        self.stage = 1;
    }

    fn gate_off(&mut self) {
        if self.stage != 0 {
            self.stage = 4;
        }
    }

    #[inline]
    fn next(&mut self, atk_ms: f32, dec_ms: f32, sus: f32, rel_ms: f32, sr: f32) -> f32 {
        let sus = sus.clamp(0.0, 1.0);
        match self.stage {
            1 => {
                let inc = 1.0 / (atk_ms.max(0.5) * 0.001 * sr);
                self.level += inc;
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = 2;
                }
            }
            2 => {
                let c = one_pole_coeff(dec_ms.max(2.0), sr);
                self.level = sus + c * (self.level - sus);
                if (self.level - sus).abs() < 1e-4 {
                    self.level = sus;
                    self.stage = 3;
                }
            }
            3 => {
                let c = one_pole_coeff(15.0, sr);
                self.level = sus + c * (self.level - sus);
            }
            4 => {
                let c = one_pole_coeff(rel_ms.max(2.0), sr);
                self.level *= c;
                if self.level < 1e-5 {
                    self.level = 0.0;
                    self.stage = 0;
                }
            }
            _ => {
                self.level = 0.0;
            }
        }
        self.level
    }
}

/// 4-pole nonlinear transistor-ladder lowpass filter (24 dB/oct) with warm `tanh` saturation.
#[derive(Debug, Clone, Copy)]
struct Ladder24 {
    s: [f32; 4],
}

impl Ladder24 {
    const fn new() -> Self {
        Self { s: [0.0; 4] }
    }

    fn reset(&mut self) {
        self.s = [0.0; 4];
    }

    #[inline]
    fn process(&mut self, input: f32, cutoff_hz: f32, reso: f32, sr: f32) -> f32 {
        let fc = cutoff_hz.clamp(25.0, sr * 0.42);
        let g = (PI * fc / sr).tan().min(1.65);
        let g_eff = g / (1.0 + g);
        let k = 3.85 * reso.clamp(0.0, 0.96);

        // Estimate zero-delay feedback from current states
        let g2 = g_eff * g_eff;
        let g3 = g2 * g_eff;
        let g4 = g2 * g2;
        let s_sum = g3 * self.s[0] + g2 * self.s[1] + g_eff * self.s[2] + self.s[3];
        let u = (input - k * s_sum.tanh()) / (1.0 + k * g4);
        let mut x = u.tanh();

        for i in 0..4 {
            let v = (x - self.s[i]) * g_eff;
            let y = v + self.s[i];
            self.s[i] = y + v;
            x = y;
        }
        // Subtle bass compensation so high resonance stays warm and weighty
        x * (1.0 + 0.35 * reso.clamp(0.0, 0.96))
    }
}

/// Compact fixed-size allpass diffuser for spring & shimmer tanks.
#[derive(Clone)]
struct FixedAllpass {
    buf: Box<[f32]>,
    idx: usize,
    delay: usize,
}

impl FixedAllpass {
    fn new(max_len: usize, delay: usize) -> Self {
        let cap = max_len.max(16);
        Self {
            buf: vec![0.0_f32; cap].into_boxed_slice(),
            idx: 0,
            delay: delay.clamp(2, cap - 2),
        }
    }

    fn set_delay(&mut self, delay: usize) {
        self.delay = delay.clamp(2, self.buf.len() - 2);
    }

    fn clear(&mut self) {
        self.buf.fill(0.0);
        self.idx = 0;
    }

    #[inline]
    fn process(&mut self, x: f32, g: f32) -> f32 {
        let len = self.buf.len();
        let r = if self.idx >= self.delay {
            self.idx - self.delay
        } else {
            self.idx + len - self.delay
        };
        let d = self.buf[r];
        let v = x + g * d;
        self.buf[self.idx] = v;
        self.idx += 1;
        if self.idx >= len {
            self.idx = 0;
        }
        d - g * v
    }
}

// ============================================================================
// 1. SYMP Paraphonic-4 — 4-Oscillator Paraphonic Analog Synth + Stereo BBD
// ============================================================================

pub const PARAPHONIC4_PARAM_COUNT: usize = 18;
pub const PARAPHONIC4_PRESET_COUNT: usize = 12;

pub mod paraphonic4_param {
    pub const PARAPHONY_MODE: u32 = 0;
    pub const WAVE_SHAPE: u32 = 1;
    pub const OSC_DETUNE: u32 = 2;
    pub const OSC_SPREAD: u32 = 3;
    pub const SUB_LEVEL: u32 = 4;
    pub const MIXER_DRIVE: u32 = 5;
    pub const CUTOFF_HZ: u32 = 6;
    pub const RESONANCE: u32 = 7;
    pub const FILTER_SPACING: u32 = 8;
    pub const FILT_ENV_AMT: u32 = 9;
    pub const ATTACK_MS: u32 = 10;
    pub const DECAY_MS: u32 = 11;
    pub const SUSTAIN: u32 = 12;
    pub const RELEASE_MS: u32 = 13;
    pub const BBD_TIME_MS: u32 = 14;
    pub const BBD_FEEDBACK: u32 = 15;
    pub const BBD_MIX: u32 = 16;
    pub const SPRING_MIX: u32 = 17;
}

static PARAPHONIC4_PARAM_SPECS: [ParamSpec; PARAPHONIC4_PARAM_COUNT] = [
    ParamSpec::new(0, "Paraphony Mode", "Osc", 0.0, 2.0, 2.0, "", true),
    ParamSpec::new(1, "Wave Shape", "Osc", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(2, "Osc Detune", "Osc", 0.0, 50.0, 12.0, "ct", false),
    ParamSpec::new(3, "Stereo Spread", "Osc", 0.0, 1.0, 0.65, "", false),
    ParamSpec::new(4, "Sub Weight", "Osc", 0.0, 1.0, 0.30, "", false),
    ParamSpec::new(5, "Mixer Drive", "Mix", 1.0, 4.5, 1.6, "x", false),
    ParamSpec::new(6, "Filter Cutoff", "Filter", 40.0, 16000.0, 2600.0, "Hz", false),
    ParamSpec::new(7, "Resonance", "Filter", 0.0, 0.94, 0.32, "", false),
    ParamSpec::new(8, "Filter Spacing", "Filter", -1.0, 1.0, 0.25, "oct", false),
    ParamSpec::new(9, "Filter Env Amt", "Filter", -1.0, 1.0, 0.48, "", false),
    ParamSpec::new(10, "Attack", "Env", 1.0, 1500.0, 18.0, "ms", false),
    ParamSpec::new(11, "Decay", "Env", 15.0, 2500.0, 420.0, "ms", false),
    ParamSpec::new(12, "Sustain", "Env", 0.0, 1.0, 0.68, "", false),
    ParamSpec::new(13, "Release", "Env", 20.0, 3000.0, 550.0, "ms", false),
    ParamSpec::new(14, "BBD Delay Time", "BBD", 30.0, 550.0, 240.0, "ms", false),
    ParamSpec::new(15, "BBD Feedback", "BBD", 0.0, 0.88, 0.42, "", false),
    ParamSpec::new(16, "BBD Mix", "BBD", 0.0, 0.75, 0.28, "", false),
    ParamSpec::new(17, "Spring Reverb", "Space", 0.0, 0.65, 0.22, "", false),
];

#[derive(Clone, Copy)]
struct Paraphonic4Preset {
    meta: PresetMeta,
    params: [f32; PARAPHONIC4_PARAM_COUNT],
}

static PARAPHONIC4_PRESETS: [Paraphonic4Preset; PARAPHONIC4_PRESET_COUNT] = [
    Paraphonic4Preset {
        meta: PresetMeta { index: 0, name: "Warm Quad Pad", category: "Pad", author: "SYMP Factory" },
        params: [2.0, 0.38, 16.0, 0.75, 0.28, 1.5, 2200.0, 0.28, 0.32, 0.42, 110.0, 700.0, 0.78, 950.0, 290.0, 0.45, 0.32, 0.28],
    },
    Paraphonic4Preset {
        meta: PresetMeta { index: 1, name: "Stereo Ladder Brass", category: "Brass", author: "SYMP Factory" },
        params: [2.0, 0.34, 14.0, 0.68, 0.22, 2.1, 1400.0, 0.36, 0.22, 0.68, 28.0, 380.0, 0.65, 320.0, 160.0, 0.24, 0.16, 0.24],
    },
    Paraphonic4Preset {
        meta: PresetMeta { index: 2, name: "BBD Cosmic Arp", category: "Pluck", author: "SYMP Factory" },
        params: [2.0, 0.62, 10.0, 0.82, 0.18, 1.8, 1800.0, 0.52, -0.35, 0.74, 2.0, 210.0, 0.15, 260.0, 330.0, 0.64, 0.48, 0.22],
    },
    Paraphonic4Preset {
        meta: PresetMeta { index: 3, name: "Velvet Paraphonic Strings", category: "Strings", author: "SYMP Factory" },
        params: [2.0, 0.46, 24.0, 0.90, 0.15, 1.4, 3400.0, 0.20, 0.42, 0.28, 220.0, 820.0, 0.84, 1100.0, 210.0, 0.38, 0.26, 0.36],
    },
    Paraphonic4Preset {
        meta: PresetMeta { index: 4, name: "Detuned Unison Bass", category: "Bass", author: "SYMP Factory" },
        params: [0.0, 0.36, 18.0, 0.35, 0.85, 3.2, 680.0, 0.44, 0.08, 0.62, 2.0, 240.0, 0.38, 160.0, 95.0, 0.12, 0.08, 0.06],
    },
    Paraphonic4Preset {
        meta: PresetMeta { index: 5, name: "Spring Tank Keys", category: "Keys", author: "SYMP Factory" },
        params: [2.0, 0.74, 8.0, 0.58, 0.25, 1.7, 2900.0, 0.26, 0.18, 0.44, 4.0, 340.0, 0.42, 410.0, 185.0, 0.30, 0.22, 0.48],
    },
    Paraphonic4Preset {
        meta: PresetMeta { index: 6, name: "Dual Cutoff Lead", category: "Lead", author: "SYMP Factory" },
        params: [1.0, 0.52, 15.0, 0.72, 0.40, 2.8, 1900.0, 0.64, 0.58, 0.56, 6.0, 290.0, 0.72, 240.0, 260.0, 0.50, 0.34, 0.18],
    },
    Paraphonic4Preset {
        meta: PresetMeta { index: 7, name: "Analog Drift Chords", category: "Pad", author: "SYMP Factory" },
        params: [2.0, 0.22, 20.0, 0.80, 0.32, 1.5, 1650.0, 0.34, -0.28, 0.38, 65.0, 560.0, 0.70, 780.0, 380.0, 0.56, 0.38, 0.32],
    },
    Paraphonic4Preset {
        meta: PresetMeta { index: 8, name: "Sub Harmonic Drone", category: "Drone", author: "SYMP Factory" },
        params: [1.0, 0.16, 28.0, 0.85, 0.92, 2.4, 920.0, 0.58, 0.48, 0.32, 320.0, 1200.0, 0.90, 1500.0, 440.0, 0.68, 0.42, 0.44],
    },
    Paraphonic4Preset {
        meta: PresetMeta { index: 9, name: "Bucket Brigade Dub", category: "Pluck", author: "SYMP Factory" },
        params: [2.0, 0.68, 9.0, 0.76, 0.20, 2.2, 1250.0, 0.60, -0.42, 0.78, 1.5, 150.0, 0.10, 190.0, 375.0, 0.76, 0.56, 0.38],
    },
    Paraphonic4Preset {
        meta: PresetMeta { index: 10, name: "Saturated Saw Stack", category: "Lead", author: "SYMP Factory" },
        params: [0.0, 0.35, 26.0, 0.62, 0.55, 3.8, 3200.0, 0.42, 0.24, 0.52, 4.0, 310.0, 0.76, 280.0, 145.0, 0.32, 0.22, 0.14],
    },
    Paraphonic4Preset {
        meta: PresetMeta { index: 11, name: "Midnight Tape Organ", category: "Keys", author: "SYMP Factory" },
        params: [2.0, 0.82, 11.0, 0.64, 0.45, 1.9, 2500.0, 0.22, 0.15, 0.18, 8.0, 480.0, 0.88, 340.0, 225.0, 0.40, 0.26, 0.42],
    },
];

const BBD_BUF_LEN: usize = 65_536;
const BBD_BUF_MASK: usize = BBD_BUF_LEN - 1;

/// Band-limited morphing analog oscillator (`0=Tri, 0.35=Saw, 0.70=Square, 1.0=Narrow Pulse`).
#[inline]
fn morph_polyblep_osc(phase: f32, dt: f32, shape: f32) -> f32 {
    let s = shape.clamp(0.0, 1.0);
    // Triangle wave
    let tri = 4.0 * (phase - 0.5).abs() - 1.0;
    // PolyBLEP Sawtooth
    let mut saw = 2.0 * phase - 1.0;
    saw -= poly_blep(phase, dt);
    // PolyBLEP Pulse (width 0.5 down to 0.18 as shape approaches 1.0)
    let pw = if s > 0.70 {
        0.5 - ((s - 0.70) / 0.30) * 0.32
    } else {
        0.5
    };
    let mut pulse = if phase < pw { 1.0 } else { -1.0 };
    pulse += poly_blep(phase, dt);
    let p2 = (phase + (1.0 - pw)) - (phase + (1.0 - pw)).floor();
    pulse -= poly_blep(p2, dt);

    if s < 0.35 {
        let t = s / 0.35;
        tri * (1.0 - t) + saw * t
    } else if s < 0.70 {
        let t = (s - 0.35) / 0.35;
        saw * (1.0 - t) + pulse * t
    } else {
        pulse
    }
}

/// 4-Oscillator Paraphonic Analog Synthesizer with Dual Stereo Ladder Filters,
/// Warm Dual-Tap Stereo BBD Delay, and Spring Reverb.
pub struct SympParaphonic4Engine {
    sr: f32,
    params: [f32; PARAPHONIC4_PARAM_COUNT],

    // 4 paraphonic oscillators
    osc_phase: [f32; 4],
    sub_phase: f32,
    osc_note: [u8; 4],
    osc_held: [bool; 4],
    osc_freq: [f32; 4],
    osc_target_freq: [f32; 4],
    osc_age: [u32; 4],
    age_counter: u32,
    active_vel: f32,
    pitch_bend_semi: f32,

    // Shared envelopes & LFOs
    amp_env: AdsrEnv,
    filt_env: AdsrEnv,
    drift_phase: [f32; 4],
    bbd_lfo_phase: f32,

    // Dual stereo 24 dB ladder filters & drive
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
    ladder_l: Ladder24,
    ladder_r: Ladder24,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,

    // Stereo BBD Analog Delay
    bbd_buf_l: Box<[f32]>,
    bbd_buf_r: Box<[f32]>,
    bbd_idx: usize,
    bbd_lp_l: f32,
    bbd_lp_r: f32,
    bbd_sat_l: Adaa1Tanh,
    bbd_sat_r: Adaa1Tanh,

    // Spring-style dispersive reverb
    spring_ap: [FixedAllpass; 4],
    spring_tank_l: Box<[f32]>,
    spring_tank_r: Box<[f32]>,
    spring_idx: usize,
    spring_len_l: usize,
    spring_len_r: usize,
    spring_lp_l: f32,
    spring_lp_r: f32,

    // Smoothers & RNG
    cutoff_smooth: Smoother,
    bbd_time_smooth: Smoother,
    rng: DetRng,
}

impl SympParaphonic4Engine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let p0 = PARAPHONIC4_PRESETS[0].params;
        let mut eng = Self {
            sr,
            params: p0,
            osc_phase: [0.0; 4],
            sub_phase: 0.0,
            osc_note: [60, 64, 67, 72],
            osc_held: [false; 4],
            osc_freq: [261.6256; 4],
            osc_target_freq: [261.6256; 4],
            osc_age: [0; 4],
            age_counter: 0,
            active_vel: 0.85,
            pitch_bend_semi: 0.0,
            amp_env: AdsrEnv::new(),
            filt_env: AdsrEnv::new(),
            drift_phase: [0.0, 0.27, 0.53, 0.79],
            bbd_lfo_phase: 0.0,
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
            ladder_l: Ladder24::new(),
            ladder_r: Ladder24::new(),
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
            bbd_buf_l: vec![0.0_f32; BBD_BUF_LEN].into_boxed_slice(),
            bbd_buf_r: vec![0.0_f32; BBD_BUF_LEN].into_boxed_slice(),
            bbd_idx: 0,
            bbd_lp_l: 0.0,
            bbd_lp_r: 0.0,
            bbd_sat_l: Adaa1Tanh::new(),
            bbd_sat_r: Adaa1Tanh::new(),
            spring_ap: [
                FixedAllpass::new(1024, 173),
                FixedAllpass::new(1024, 241),
                FixedAllpass::new(1024, 337),
                FixedAllpass::new(1024, 463),
            ],
            spring_tank_l: vec![0.0_f32; 8192].into_boxed_slice(),
            spring_tank_r: vec![0.0_f32; 8192].into_boxed_slice(),
            spring_idx: 0,
            spring_len_l: 2897,
            spring_len_r: 3343,
            spring_lp_l: 0.0,
            spring_lp_r: 0.0,
            cutoff_smooth: Smoother::new(p0[paraphonic4_param::CUTOFF_HZ as usize], 8.0, sr),
            bbd_time_smooth: Smoother::new(p0[paraphonic4_param::BBD_TIME_MS as usize], 25.0, sr),
            rng: DetRng::new(0x9A4A_9404_1234_5678),
        };
        eng.update_spring_sr();
        eng.load_preset(0);
        eng
    }

    fn update_spring_sr(&mut self) {
        let s = (self.sr / 48_000.0).clamp(0.5, 2.0);
        self.spring_ap[0].set_delay((173.0 * s) as usize);
        self.spring_ap[1].set_delay((241.0 * s) as usize);
        self.spring_ap[2].set_delay((337.0 * s) as usize);
        self.spring_ap[3].set_delay((463.0 * s) as usize);
        self.spring_len_l = ((2897.0 * s) as usize).clamp(128, self.spring_tank_l.len() - 8);
        self.spring_len_r = ((3343.0 * s) as usize).clamp(128, self.spring_tank_r.len() - 8);
    }

    fn note_on(&mut self, note: u8, velocity: f32) {
        let hz = midi_note_to_hz(note as f32);
        self.active_vel = velocity.clamp(0.05, 1.0);
        self.age_counter = self.age_counter.wrapping_add(1);
        let mode = self.params[paraphonic4_param::PARAPHONY_MODE as usize].round() as u8;

        match mode {
            0 => {
                // Unison / Mono: all 4 oscillators track the played note
                for i in 0..4 {
                    self.osc_note[i] = note;
                    self.osc_held[i] = true;
                    self.osc_target_freq[i] = hz;
                    self.osc_age[i] = self.age_counter;
                }
            }
            1 => {
                // Duo (2+2): pair 0 (osc 0,1) and pair 1 (osc 2,3)
                let pair = if !self.osc_held[0] {
                    0
                } else if !self.osc_held[2] {
                    1
                } else if self.osc_age[0] <= self.osc_age[2] {
                    0
                } else {
                    1
                };
                let base = pair * 2;
                for o in base..base + 2 {
                    self.osc_note[o] = note;
                    self.osc_held[o] = true;
                    self.osc_target_freq[o] = hz;
                    self.osc_age[o] = self.age_counter;
                }
            }
            _ => {
                // Quad 4-Voice Paraphonic: allocate free oscillator or steal oldest
                let mut slot = None;
                for i in 0..4 {
                    if self.osc_held[i] && self.osc_note[i] == note {
                        slot = Some(i);
                        break;
                    }
                }
                if slot.is_none() {
                    for i in 0..4 {
                        if !self.osc_held[i] {
                            slot = Some(i);
                            break;
                        }
                    }
                }
                let idx = slot.unwrap_or_else(|| {
                    let mut oldest = 0;
                    for i in 1..4 {
                        if self.osc_age[i] < self.osc_age[oldest] {
                            oldest = i;
                        }
                    }
                    oldest
                });
                let any_previously_held = self.osc_held.iter().any(|&h| h);
                self.osc_note[idx] = note;
                self.osc_held[idx] = true;
                self.osc_target_freq[idx] = hz;
                self.osc_age[idx] = self.age_counter;
                // If this is the first note of a fresh chord, initialize idle oscillators to it
                if !any_previously_held {
                    for i in 0..4 {
                        if !self.osc_held[i] {
                            self.osc_target_freq[i] = hz;
                            self.osc_freq[i] = hz;
                        }
                    }
                }
            }
        }

        self.amp_env.gate_on();
        self.filt_env.gate_on();
    }

    fn note_off(&mut self, note: u8) {
        for i in 0..4 {
            if self.osc_held[i] && self.osc_note[i] == note {
                self.osc_held[i] = false;
            }
        }
        if !self.osc_held.iter().any(|&h| h) {
            self.amp_env.gate_off();
            self.filt_env.gate_off();
        }
    }
}

impl SympInstrument for SympParaphonic4Engine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.paraphonic4"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Quadra-4"
    }

    fn category(&self) -> &'static str {
        "Analog Poly"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &PARAPHONIC4_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        self.params.get(id as usize).copied().unwrap_or(0.0)
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < PARAPHONIC4_PARAM_COUNT {
            let v = PARAPHONIC4_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = v;
            if id == paraphonic4_param::CUTOFF_HZ {
                self.cutoff_smooth.set_target(v);
            } else if id == paraphonic4_param::BBD_TIME_MS {
                self.bbd_time_smooth.set_target(v);
            }
        }
    }

    fn preset_count(&self) -> usize {
        PARAPHONIC4_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        PARAPHONIC4_PRESETS[index.min(PARAPHONIC4_PRESET_COUNT - 1)].meta
    }

    fn load_preset(&mut self, index: usize) {
        let p = &PARAPHONIC4_PRESETS[index.min(PARAPHONIC4_PRESET_COUNT - 1)];
        self.params = p.params;
        self.cutoff_smooth.reset(self.params[paraphonic4_param::CUTOFF_HZ as usize]);
        self.bbd_time_smooth.reset(self.params[paraphonic4_param::BBD_TIME_MS as usize]);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.dc_l.set_sample_rate(self.sr, 16.0);
        self.dc_r.set_sample_rate(self.sr, 16.0);
        self.cutoff_smooth.set_time_ms(8.0, self.sr);
        self.bbd_time_smooth.set_time_ms(25.0, self.sr);
        self.update_spring_sr();
    }

    fn reset(&mut self) {
        self.osc_phase = [0.0; 4];
        self.sub_phase = 0.0;
        self.osc_note = [60, 64, 67, 72];
        self.osc_held = [false; 4];
        self.osc_freq = [261.6256; 4];
        self.osc_target_freq = [261.6256; 4];
        self.osc_age = [0; 4];
        self.age_counter = 0;
        self.active_vel = 0.85;
        self.pitch_bend_semi = 0.0;
        self.amp_env.reset();
        self.filt_env.reset();
        self.drift_phase = [0.0, 0.27, 0.53, 0.79];
        self.bbd_lfo_phase = 0.0;
        self.sat_l.clear();
        self.sat_r.clear();
        self.ladder_l.reset();
        self.ladder_r.reset();
        self.dc_l.clear();
        self.dc_r.clear();
        self.bbd_buf_l.fill(0.0);
        self.bbd_buf_r.fill(0.0);
        self.bbd_idx = 0;
        self.bbd_lp_l = 0.0;
        self.bbd_lp_r = 0.0;
        self.bbd_sat_l.clear();
        self.bbd_sat_r.clear();
        for ap in &mut self.spring_ap {
            ap.clear();
        }
        self.spring_tank_l.fill(0.0);
        self.spring_tank_r.fill(0.0);
        self.spring_idx = 0;
        self.spring_lp_l = 0.0;
        self.spring_lp_r = 0.0;
        self.cutoff_smooth.reset(self.params[paraphonic4_param::CUTOFF_HZ as usize]);
        self.bbd_time_smooth.reset(self.params[paraphonic4_param::BBD_TIME_MS as usize]);
        self.rng = DetRng::new(0x9A4A_9404_1234_5678);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        let shape = self.params[paraphonic4_param::WAVE_SHAPE as usize];
        let detune_ct = self.params[paraphonic4_param::OSC_DETUNE as usize];
        let spread = self.params[paraphonic4_param::OSC_SPREAD as usize];
        let sub_lvl = self.params[paraphonic4_param::SUB_LEVEL as usize];
        let drive = self.params[paraphonic4_param::MIXER_DRIVE as usize];
        let reso = self.params[paraphonic4_param::RESONANCE as usize];
        let spacing_oct = self.params[paraphonic4_param::FILTER_SPACING as usize];
        let f_env_amt = self.params[paraphonic4_param::FILT_ENV_AMT as usize];
        let atk_ms = self.params[paraphonic4_param::ATTACK_MS as usize];
        let dec_ms = self.params[paraphonic4_param::DECAY_MS as usize];
        let sus = self.params[paraphonic4_param::SUSTAIN as usize];
        let rel_ms = self.params[paraphonic4_param::RELEASE_MS as usize];
        let bbd_fb = self.params[paraphonic4_param::BBD_FEEDBACK as usize];
        let bbd_mix = self.params[paraphonic4_param::BBD_MIX as usize];
        let spring_mix = self.params[paraphonic4_param::SPRING_MIX as usize];

        let glide_c = one_pole_coeff(12.0, self.sr);
        let bbd_lp_a = lp_coeff_hz(3400.0, self.sr);
        let spring_lp_a = lp_coeff_hz(4200.0, self.sr);
        let detune_factors = [-1.0_f32, -0.33, 0.35, 1.0];
        let drift_rates = [0.19_f32, 0.27, 0.31, 0.23];
        let pan_offsets = [-0.75_f32, 0.75, -0.45, 0.45];

        for i in 0..frames {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= i {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => self.note_on(note, velocity),
                    SympEventKind::NoteOff { note } => self.note_off(note),
                    SympEventKind::PitchBend { semitones } => self.pitch_bend_semi = semitones,
                    _ => {}
                }
                ev_idx += 1;
            }

            let amp = self.amp_env.next(atk_ms, dec_ms, sus, rel_ms, self.sr) * self.active_vel;
            let f_env = self.filt_env.next(atk_ms * 0.85, dec_ms, sus * 0.65, rel_ms * 0.9, self.sr);
            let bend_mul = 2.0_f32.powf(self.pitch_bend_semi / 12.0);

            // 4 paraphonic oscillators with analog drift & stereo spread
            let mut mix_l = 0.0_f32;
            let mut mix_r = 0.0_f32;

            for o in 0..4 {
                self.osc_freq[o] = self.osc_target_freq[o] + glide_c * (self.osc_freq[o] - self.osc_target_freq[o]);
                self.drift_phase[o] += drift_rates[o] / self.sr;
                if self.drift_phase[o] >= 1.0 {
                    self.drift_phase[o] -= 1.0;
                }
                let drift_ct = 2.8 * (self.drift_phase[o] * TAU).sin();
                let total_ct = detune_ct * detune_factors[o] + drift_ct;
                let freq = (self.osc_freq[o] * bend_mul * 2.0_f32.powf(total_ct / 1200.0)).clamp(18.0, self.sr * 0.45);
                let dt = freq / self.sr;
                let s = morph_polyblep_osc(self.osc_phase[o], dt, shape);
                self.osc_phase[o] += dt;
                if self.osc_phase[o] >= 1.0 {
                    self.osc_phase[o] -= 1.0;
                }
                let pan = (pan_offsets[o] * spread).clamp(-0.9, 0.9);
                let gl = 0.5 * (1.0 - pan * 0.55);
                let gr = 0.5 * (1.0 + pan * 0.55);
                mix_l += s * gl;
                mix_r += s * gr;
            }

            // Sub-octave weight tracking oscillator 0
            let sub_dt = (self.osc_freq[0] * 0.5 * bend_mul / self.sr).clamp(1e-5, 0.45);
            let sub_s = if self.sub_phase < 0.5 { 1.0 } else { -1.0 }
                + poly_blep(self.sub_phase, sub_dt)
                - poly_blep((self.sub_phase + 0.5) - (self.sub_phase + 0.5).floor(), sub_dt);
            self.sub_phase += sub_dt;
            if self.sub_phase >= 1.0 {
                self.sub_phase -= 1.0;
            }

            let noise = self.rng.next_bipolar() * 0.012;
            let pre_l = (mix_l * 0.55 + sub_s * sub_lvl * 0.32 + noise) * drive;
            let pre_r = (mix_r * 0.55 + sub_s * sub_lvl * 0.32 - noise) * drive;

            let sat_l = self.sat_l.process(pre_l);
            let sat_r = self.sat_r.process(pre_r);

            // Dual stereo 24 dB ladder filters with stereo spacing
            let base_cut = self.cutoff_smooth.next();
            let env_oct = f_env_amt * f_env * 4.2;
            let cut_l = (base_cut * 2.0_f32.powf(env_oct - 0.5 * spacing_oct)).clamp(35.0, self.sr * 0.42);
            let cut_r = (base_cut * 2.0_f32.powf(env_oct + 0.5 * spacing_oct)).clamp(35.0, self.sr * 0.42);

            let fl = self.dc_l.process(self.ladder_l.process(sat_l, cut_l, reso, self.sr)) * amp;
            let fr = self.dc_r.process(self.ladder_r.process(sat_r, cut_r, reso, self.sr)) * amp;

            // Warm dual-tap Stereo BBD Analog Delay
            self.bbd_lfo_phase += 0.42 / self.sr;
            if self.bbd_lfo_phase >= 1.0 {
                self.bbd_lfo_phase -= 1.0;
            }
            let bbd_ms = self.bbd_time_smooth.next();
            let bbd_mod = 1.6 * (self.bbd_lfo_phase * TAU).sin();
            let d_l = ((bbd_ms + bbd_mod) * 0.001 * self.sr).clamp(16.0, (BBD_BUF_LEN - 8) as f32);
            let d_r = ((bbd_ms * 0.75 - bbd_mod) * 0.001 * self.sr).clamp(16.0, (BBD_BUF_LEN - 8) as f32);

            let tap_l = read_hermite_pow2(&self.bbd_buf_l, self.bbd_idx, d_l, BBD_BUF_MASK);
            let tap_r = read_hermite_pow2(&self.bbd_buf_r, self.bbd_idx, d_r, BBD_BUF_MASK);
            self.bbd_lp_l = (1.0 - bbd_lp_a) * tap_l + bbd_lp_a * self.bbd_lp_l;
            self.bbd_lp_r = (1.0 - bbd_lp_a) * tap_r + bbd_lp_a * self.bbd_lp_r;

            // Ping-pong cross-coupled BBD feedback with bucket-brigade soft saturation
            let bbd_in_l = self.bbd_sat_l.process((fl + self.bbd_lp_r * bbd_fb) * 1.15);
            let bbd_in_r = self.bbd_sat_r.process((fr + self.bbd_lp_l * bbd_fb) * 1.15);
            self.bbd_buf_l[self.bbd_idx] = bbd_in_l;
            self.bbd_buf_r[self.bbd_idx] = bbd_in_r;
            self.bbd_idx = (self.bbd_idx + 1) & BBD_BUF_MASK;

            let post_bbd_l = fl * (1.0 - bbd_mix * 0.45) + self.bbd_lp_l * bbd_mix;
            let post_bbd_r = fr * (1.0 - bbd_mix * 0.45) + self.bbd_lp_r * bbd_mix;

            // Spring-style dispersive reverb
            let sp_mono = 0.5 * (post_bbd_l + post_bbd_r);
            let mut sp = self.spring_ap[0].process(sp_mono, 0.68);
            sp = self.spring_ap[1].process(sp, 0.64);
            sp = self.spring_ap[2].process(sp, 0.58);
            sp = self.spring_ap[3].process(sp, 0.52);

            let tlen = self.spring_tank_l.len();
            let rl = (self.spring_idx + tlen - self.spring_len_l) % tlen;
            let rr = (self.spring_idx + tlen - self.spring_len_r) % tlen;
            let tank_rd_l = self.spring_tank_l[rl];
            let tank_rd_r = self.spring_tank_r[rr];
            self.spring_lp_l = (1.0 - spring_lp_a) * tank_rd_l + spring_lp_a * self.spring_lp_l;
            self.spring_lp_r = (1.0 - spring_lp_a) * tank_rd_r + spring_lp_a * self.spring_lp_r;

            self.spring_tank_l[self.spring_idx] = (sp + 0.62 * self.spring_lp_r).tanh();
            self.spring_tank_r[self.spring_idx] = (-sp + 0.62 * self.spring_lp_l).tanh();
            self.spring_idx = (self.spring_idx + 1) % tlen;

            let final_l = post_bbd_l + self.spring_lp_l * spring_mix * 0.72;
            let final_r = post_bbd_r + self.spring_lp_r * spring_mix * 0.72;

            out_l[i] = soft_limit(final_l * 0.85);
            out_r[i] = soft_limit(final_r * 0.85);
        }
    }
}

// ============================================================================
// 2. SYMP Hydrate — Organic Water-Droplet, Rain, Crackle & Shimmer Texture
// ============================================================================

pub const HYDRATE_PARAM_COUNT: usize = 14;
pub const HYDRATE_PRESET_COUNT: usize = 10;

pub mod hydrate_param {
    pub const DROP_DENSITY: u32 = 0;
    pub const DROP_CHIRP: u32 = 1;
    pub const DROP_RESONANCE: u32 = 2;
    pub const DROP_DECAY_MS: u32 = 3;
    pub const DROP_LEVEL: u32 = 4;
    pub const NOISE_COLOR: u32 = 5;
    pub const BED_TONE_HZ: u32 = 6;
    pub const BED_LEVEL: u32 = 7;
    pub const CRACKLE_AMT: u32 = 8;
    pub const BINAURAL_SCATTER: u32 = 9;
    pub const TIDE_RATE_HZ: u32 = 10;
    pub const SHIMMER_MIX: u32 = 11;
    pub const SHIMMER_DECAY: u32 = 12;
    pub const MASTER_GAIN_DB: u32 = 13;
}

static HYDRATE_PARAM_SPECS: [ParamSpec; HYDRATE_PARAM_COUNT] = [
    ParamSpec::new(0, "Drop Density", "Drops", 0.5, 45.0, 14.0, "Hz", false),
    ParamSpec::new(1, "Bubble Chirp", "Drops", -0.5, 1.2, 0.55, "", false),
    ParamSpec::new(2, "Drop Resonance", "Drops", 0.1, 0.98, 0.72, "", false),
    ParamSpec::new(3, "Drop Decay", "Drops", 8.0, 450.0, 95.0, "ms", false),
    ParamSpec::new(4, "Drop Level", "Drops", 0.0, 1.0, 0.78, "", false),
    ParamSpec::new(5, "Noise Color", "Bed", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(6, "Bed Tone", "Bed", 120.0, 9000.0, 1800.0, "Hz", false),
    ParamSpec::new(7, "Bed Level", "Bed", 0.0, 1.0, 0.36, "", false),
    ParamSpec::new(8, "Crystal Crackle", "Texture", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(9, "Binaural Scatter", "Space", 0.0, 1.0, 0.72, "", false),
    ParamSpec::new(10, "Tide Rate", "Mod", 0.05, 3.0, 0.24, "Hz", false),
    ParamSpec::new(11, "Shimmer Mix", "Space", 0.0, 0.85, 0.38, "", false),
    ParamSpec::new(12, "Shimmer Decay", "Space", 0.1, 0.92, 0.65, "", false),
    ParamSpec::new(13, "Master Gain", "Out", -18.0, 6.0, 0.0, "dB", false),
];

#[derive(Clone, Copy)]
struct HydratePreset {
    meta: PresetMeta,
    params: [f32; HYDRATE_PARAM_COUNT],
}

static HYDRATE_PRESETS: [HydratePreset; HYDRATE_PRESET_COUNT] = [
    HydratePreset {
        meta: PresetMeta { index: 0, name: "Cavern Water Drops", category: "Organic", author: "SYMP Factory" },
        params: [12.0, 0.72, 0.82, 115.0, 0.85, 0.22, 950.0, 0.28, 0.12, 0.78, 0.18, 0.52, 0.76, 0.0],
    },
    HydratePreset {
        meta: PresetMeta { index: 1, name: "Summer Rain Canopy", category: "Rain", author: "SYMP Factory" },
        params: [34.0, 0.35, 0.55, 42.0, 0.68, 0.56, 2600.0, 0.62, 0.32, 0.88, 0.22, 0.30, 0.54, 0.0],
    },
    HydratePreset {
        meta: PresetMeta { index: 2, name: "Crystal Ice Crackle", category: "Texture", author: "SYMP Factory" },
        params: [20.0, -0.25, 0.90, 140.0, 0.65, 0.82, 4800.0, 0.24, 0.86, 0.84, 0.45, 0.46, 0.68, 0.0],
    },
    HydratePreset {
        meta: PresetMeta { index: 3, name: "Tidal Foam Wash", category: "Ambient", author: "SYMP Factory" },
        params: [16.0, 0.45, 0.48, 85.0, 0.48, 0.15, 1100.0, 0.78, 0.18, 0.65, 0.14, 0.44, 0.72, 0.0],
    },
    HydratePreset {
        meta: PresetMeta { index: 4, name: "Resonant Raindrops", category: "Melodic", author: "SYMP Factory" },
        params: [18.0, 0.62, 0.94, 210.0, 0.90, 0.40, 1650.0, 0.22, 0.15, 0.82, 0.30, 0.58, 0.78, 0.0],
    },
    HydratePreset {
        meta: PresetMeta { index: 5, name: "Glass Membrane Shimmer", category: "Shimmer", author: "SYMP Factory" },
        params: [14.0, -0.10, 0.96, 320.0, 0.82, 0.65, 3200.0, 0.20, 0.42, 0.92, 0.16, 0.78, 0.88, -1.0],
    },
    HydratePreset {
        meta: PresetMeta { index: 6, name: "Forest Brook Bed", category: "Organic", author: "SYMP Factory" },
        params: [26.0, 0.58, 0.64, 65.0, 0.74, 0.34, 1450.0, 0.54, 0.22, 0.74, 0.38, 0.26, 0.48, 0.0],
    },
    HydratePreset {
        meta: PresetMeta { index: 7, name: "Fizzy Mineral Mist", category: "ASMR", author: "SYMP Factory" },
        params: [42.0, 0.88, 0.70, 26.0, 0.72, 0.90, 6200.0, 0.38, 0.78, 0.95, 0.65, 0.28, 0.45, 0.0],
    },
    HydratePreset {
        meta: PresetMeta { index: 8, name: "Deep Subterranean Drip", category: "Drone", author: "SYMP Factory" },
        params: [8.0, 0.95, 0.88, 260.0, 0.88, 0.08, 480.0, 0.45, 0.08, 0.68, 0.09, 0.66, 0.85, 0.0],
    },
    HydratePreset {
        meta: PresetMeta { index: 9, name: "Dewdrop Wind Chimes", category: "Melodic", author: "SYMP Factory" },
        params: [15.0, 0.08, 0.97, 390.0, 0.86, 0.50, 2900.0, 0.18, 0.36, 0.90, 0.26, 0.64, 0.82, -0.5],
    },
];

const DROPLET_VOICES: usize = 12;
const SHIMMER_BUF_LEN: usize = 8192;
const SHIMMER_BUF_MASK: usize = SHIMMER_BUF_LEN - 1;

#[derive(Debug, Clone, Copy)]
struct DropletVoice {
    active: bool,
    phase: f32,
    base_freq: f32,
    chirp: f32,
    age_s: f32,
    env: f32,
    decay_coeff: f32,
    pan: f32,
    amp: f32,
    overtone_phase: f32,
    overtone_ratio: f32,
}

impl DropletVoice {
    const fn new() -> Self {
        Self {
            active: false,
            phase: 0.0,
            base_freq: 440.0,
            chirp: 0.5,
            age_s: 0.0,
            env: 0.0,
            decay_coeff: 0.999,
            pan: 0.0,
            amp: 0.0,
            overtone_phase: 0.0,
            overtone_ratio: 2.756,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.phase = 0.0;
        self.age_s = 0.0;
        self.env = 0.0;
        self.overtone_phase = 0.0;
    }
}

/// Organic micro-texture, water-droplet, rain, crystal-crackle & resonant shimmer synthesizer.
pub struct SympHydrateEngine {
    sr: f32,
    params: [f32; HYDRATE_PARAM_COUNT],

    voices: [DropletVoice; DROPLET_VOICES],
    next_voice: usize,
    root_note: u8,
    notes_held: u8,
    gate_env: f32,
    vel: f32,

    // Pink & brown noise state
    pink_b: [f32; 7],
    brown_l: f32,
    brown_r: f32,
    bed_svf_l: CytomicSvf,
    bed_svf_r: CytomicSvf,
    crackle_svf_l: CytomicSvf,
    crackle_svf_r: CytomicSvf,
    tide_phase: f32,

    // Diffuse octave-shimmer reverb tank
    shim_ap: [FixedAllpass; 4],
    shim_buf_l: Box<[f32]>,
    shim_buf_r: Box<[f32]>,
    shim_idx: usize,
    shim_read_pos: f32,
    shim_lp_l: f32,
    shim_lp_r: f32,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,

    rng: DetRng,
    tone_smooth: Smoother,
}

impl SympHydrateEngine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let p0 = HYDRATE_PRESETS[0].params;
        let mut eng = Self {
            sr,
            params: p0,
            voices: [DropletVoice::new(); DROPLET_VOICES],
            next_voice: 0,
            root_note: 60,
            notes_held: 0,
            gate_env: 0.0,
            vel: 0.85,
            pink_b: [0.0; 7],
            brown_l: 0.0,
            brown_r: 0.0,
            bed_svf_l: CytomicSvf::new(),
            bed_svf_r: CytomicSvf::new(),
            crackle_svf_l: CytomicSvf::new(),
            crackle_svf_r: CytomicSvf::new(),
            tide_phase: 0.0,
            shim_ap: [
                FixedAllpass::new(1024, 193),
                FixedAllpass::new(1024, 281),
                FixedAllpass::new(1024, 419),
                FixedAllpass::new(1024, 577),
            ],
            shim_buf_l: vec![0.0_f32; SHIMMER_BUF_LEN].into_boxed_slice(),
            shim_buf_r: vec![0.0_f32; SHIMMER_BUF_LEN].into_boxed_slice(),
            shim_idx: 0,
            shim_read_pos: 0.0,
            shim_lp_l: 0.0,
            shim_lp_r: 0.0,
            dc_l: SrDcBlocker::new(sr, 18.0),
            dc_r: SrDcBlocker::new(sr, 18.0),
            rng: DetRng::new(0x48D8_A7E0_CAFE_BABE),
            tone_smooth: Smoother::new(p0[hydrate_param::BED_TONE_HZ as usize], 14.0, sr),
        };
        eng.update_sr_delays();
        eng.load_preset(0);
        eng
    }

    fn update_sr_delays(&mut self) {
        let s = (self.sr / 48_000.0).clamp(0.5, 2.0);
        self.shim_ap[0].set_delay((193.0 * s) as usize);
        self.shim_ap[1].set_delay((281.0 * s) as usize);
        self.shim_ap[2].set_delay((419.0 * s) as usize);
        self.shim_ap[3].set_delay((577.0 * s) as usize);
    }

    fn spawn_droplet(&mut self, base_hz: f32, amp_scale: f32) {
        // Pentatonic/harmonic scatter intervals around played pitch
        const RATIOS: [f32; 8] = [0.5, 1.0, 1.125, 1.25, 1.5, 1.875, 2.0, 2.5];
        let r_idx = (self.rng.next_u32() as usize) & 7;
        let detune = 1.0 + self.rng.next_bipolar() * 0.03;
        let freq = (base_hz * RATIOS[r_idx] * detune).clamp(65.0, self.sr * 0.36);

        let dec_ms = self.params[hydrate_param::DROP_DECAY_MS as usize]
            * (0.55 + 0.75 * (self.rng.next_bipolar() * 0.5 + 0.5));
        let chirp = self.params[hydrate_param::DROP_CHIRP as usize]
            * (0.75 + 0.5 * (self.rng.next_bipolar() * 0.5 + 0.5));
        let scatter = self.params[hydrate_param::BINAURAL_SCATTER as usize];
        let pan = self.rng.next_bipolar() * scatter;

        let v = &mut self.voices[self.next_voice];
        self.next_voice = (self.next_voice + 1) % DROPLET_VOICES;
        v.active = true;
        v.phase = 0.0;
        v.overtone_phase = 0.0;
        v.base_freq = freq;
        v.chirp = chirp;
        v.age_s = 0.0;
        v.env = 1.0;
        v.decay_coeff = one_pole_coeff(dec_ms.max(4.0), self.sr);
        v.pan = pan.clamp(-0.95, 0.95);
        v.amp = amp_scale * (0.55 + 0.45 * (self.rng.next_bipolar() * 0.5 + 0.5));
        // Circular membrane inharmonic ratio (~2.756) or glass harmonic (~2.01)
        v.overtone_ratio = if chirp < 0.0 { 2.756 } else { 2.01 };
    }

    #[inline]
    fn next_pink(&mut self, white: f32) -> f32 {
        self.pink_b[0] = 0.99886 * self.pink_b[0] + white * 0.0555179;
        self.pink_b[1] = 0.99332 * self.pink_b[1] + white * 0.0750759;
        self.pink_b[2] = 0.96900 * self.pink_b[2] + white * 0.1538520;
        self.pink_b[3] = 0.86650 * self.pink_b[3] + white * 0.3104856;
        self.pink_b[4] = 0.55000 * self.pink_b[4] + white * 0.5329522;
        self.pink_b[5] = -0.7616 * self.pink_b[5] - white * 0.0168980;
        let out = self.pink_b[0]
            + self.pink_b[1]
            + self.pink_b[2]
            + self.pink_b[3]
            + self.pink_b[4]
            + self.pink_b[5]
            + self.pink_b[6]
            + white * 0.5362;
        self.pink_b[6] = white * 0.115926;
        out * 0.14
    }
}

impl SympInstrument for SympHydrateEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.hydrate"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Droplet"
    }

    fn category(&self) -> &'static str {
        "Texture"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &HYDRATE_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        self.params.get(id as usize).copied().unwrap_or(0.0)
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < HYDRATE_PARAM_COUNT {
            let v = HYDRATE_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = v;
            if id == hydrate_param::BED_TONE_HZ {
                self.tone_smooth.set_target(v);
            }
        }
    }

    fn preset_count(&self) -> usize {
        HYDRATE_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        HYDRATE_PRESETS[index.min(HYDRATE_PRESET_COUNT - 1)].meta
    }

    fn load_preset(&mut self, index: usize) {
        let p = &HYDRATE_PRESETS[index.min(HYDRATE_PRESET_COUNT - 1)];
        self.params = p.params;
        self.tone_smooth.reset(self.params[hydrate_param::BED_TONE_HZ as usize]);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.dc_l.set_sample_rate(self.sr, 18.0);
        self.dc_r.set_sample_rate(self.sr, 18.0);
        self.tone_smooth.set_time_ms(14.0, self.sr);
        self.update_sr_delays();
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.next_voice = 0;
        self.root_note = 60;
        self.notes_held = 0;
        self.gate_env = 0.0;
        self.vel = 0.85;
        self.pink_b = [0.0; 7];
        self.brown_l = 0.0;
        self.brown_r = 0.0;
        self.bed_svf_l.clear();
        self.bed_svf_r.clear();
        self.crackle_svf_l.clear();
        self.crackle_svf_r.clear();
        self.tide_phase = 0.0;
        for ap in &mut self.shim_ap {
            ap.clear();
        }
        self.shim_buf_l.fill(0.0);
        self.shim_buf_r.fill(0.0);
        self.shim_idx = 0;
        self.shim_read_pos = 0.0;
        self.shim_lp_l = 0.0;
        self.shim_lp_r = 0.0;
        self.dc_l.clear();
        self.dc_r.clear();
        self.rng = DetRng::new(0x48D8_A7E0_CAFE_BABE);
        self.tone_smooth.reset(self.params[hydrate_param::BED_TONE_HZ as usize]);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        let density = self.params[hydrate_param::DROP_DENSITY as usize];
        let drop_reso = self.params[hydrate_param::DROP_RESONANCE as usize];
        let drop_lvl = self.params[hydrate_param::DROP_LEVEL as usize];
        let noise_color = self.params[hydrate_param::NOISE_COLOR as usize];
        let bed_lvl = self.params[hydrate_param::BED_LEVEL as usize];
        let crackle_amt = self.params[hydrate_param::CRACKLE_AMT as usize];
        let scatter = self.params[hydrate_param::BINAURAL_SCATTER as usize];
        let tide_rate = self.params[hydrate_param::TIDE_RATE_HZ as usize];
        let shim_mix = self.params[hydrate_param::SHIMMER_MIX as usize];
        let shim_dec = self.params[hydrate_param::SHIMMER_DECAY as usize];
        let master_gain = db_to_lin(self.params[hydrate_param::MASTER_GAIN_DB as usize]);

        let gate_atk = 1.0 - one_pole_coeff(25.0, self.sr);
        let gate_rel = 1.0 - one_pole_coeff(320.0, self.sr);
        let shim_lp_a = lp_coeff_hz(5200.0, self.sr);
        let dt_sec = 1.0 / self.sr;
        let drop_prob = (density / self.sr).clamp(0.0, 0.05);
        let crackle_prob = (crackle_amt * 95.0 / self.sr).clamp(0.0, 0.04);

        for i in 0..frames {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= i {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => {
                        self.root_note = note;
                        self.notes_held = self.notes_held.saturating_add(1);
                        self.vel = velocity.clamp(0.1, 1.0);
                        // Immediate pitch-tracked droplet cluster on note attack
                        let base_hz = midi_note_to_hz(note as f32).clamp(110.0, 2600.0);
                        self.spawn_droplet(base_hz, self.vel);
                        self.spawn_droplet(base_hz * 1.5, self.vel * 0.72);
                    }
                    SympEventKind::NoteOff { .. } => {
                        self.notes_held = self.notes_held.saturating_sub(1);
                    }
                    _ => {}
                }
                ev_idx += 1;
            }

            let target_gate = if self.notes_held > 0 { self.vel } else { 0.0 };
            let g_c = if target_gate > self.gate_env { gate_atk } else { gate_rel };
            self.gate_env += g_c * (target_gate - self.gate_env);

            // Stochastic Poisson droplet spawner while gated
            if self.notes_held > 0 {
                let u = (self.rng.next_u32() as f32) * (1.0 / 4_294_967_296.0);
                if u < drop_prob {
                    let base_hz = midi_note_to_hz(self.root_note as f32).clamp(110.0, 2600.0);
                    self.spawn_droplet(base_hz, self.vel);
                }
            }

            // Render active resonant bubble / membrane droplets
            let mut d_l = 0.0_f32;
            let mut d_r = 0.0_f32;
            let overtone_amt = (1.0 - drop_reso) * 0.45 + 0.12;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                // Minnaert bubble chirp: exponential frequency rise/fall
                let chirp_env = 1.0 - (-v.age_s * 38.0).exp();
                let inst_freq = (v.base_freq * (1.0 + v.chirp * chirp_env)).clamp(40.0, self.sr * 0.44);
                let s1 = (v.phase * TAU).sin();
                let s2 = (v.overtone_phase * TAU).sin();
                let sample = (s1 + overtone_amt * s2 * v.env) * v.env * v.amp;

                let gl = 0.5 * (1.0 - v.pan);
                let gr = 0.5 * (1.0 + v.pan);
                d_l += sample * gl;
                d_r += sample * gr;

                v.phase += inst_freq * dt_sec;
                if v.phase >= 1.0 {
                    v.phase -= 1.0;
                }
                v.overtone_phase += (inst_freq * v.overtone_ratio).min(self.sr * 0.45) * dt_sec;
                if v.overtone_phase >= 1.0 {
                    v.overtone_phase -= 1.0;
                }
                v.age_s += dt_sec;
                v.env *= v.decay_coeff;
                if v.env < 1e-4 {
                    v.active = false;
                }
            }

            // Filtered Brown / Pink / Mist noise bed with organic tide LFO
            self.tide_phase += tide_rate * dt_sec;
            if self.tide_phase >= 1.0 {
                self.tide_phase -= 1.0;
            }
            let tide = 0.65 + 0.35 * (self.tide_phase * TAU).sin();

            let wl = self.rng.next_bipolar();
            let wr = self.rng.next_bipolar();
            let pink = self.next_pink(0.5 * (wl + wr));
            self.brown_l = (self.brown_l * 0.975 + wl * 0.09).clamp(-1.0, 1.0);
            self.brown_r = (self.brown_r * 0.975 + wr * 0.09).clamp(-1.0, 1.0);

            let bed_raw_l = if noise_color < 0.5 {
                let t = noise_color * 2.0;
                self.brown_l * (1.0 - t) + (pink + wl * 0.15) * t
            } else {
                let t = (noise_color - 0.5) * 2.0;
                (pink + wl * 0.15) * (1.0 - t) + wl * 0.45 * t
            };
            let bed_raw_r = if noise_color < 0.5 {
                let t = noise_color * 2.0;
                self.brown_r * (1.0 - t) + (pink + wr * 0.15) * t
            } else {
                let t = (noise_color - 0.5) * 2.0;
                (pink + wr * 0.15) * (1.0 - t) + wr * 0.45 * t
            };

            let bed_fc = self.tone_smooth.next() * (0.7 + 0.6 * tide);
            let bed_l = self.bed_svf_l.process(bed_raw_l, bed_fc, 1.1, SvfMode::Lp12, self.sr) * bed_lvl * self.gate_env;
            let bed_r = self.bed_svf_r.process(bed_raw_r, bed_fc * 1.07, 1.1, SvfMode::Lp12, self.sr) * bed_lvl * self.gate_env;

            // Crystal crackle micro-pops
            let mut crk_in_l = 0.0_f32;
            let mut crk_in_r = 0.0_f32;
            if crackle_amt > 0.001 && self.gate_env > 0.005 {
                let u = (self.rng.next_u32() as f32) * (1.0 / 4_294_967_296.0);
                if u < crackle_prob {
                    let spike = self.rng.next_bipolar() * 1.4 * self.gate_env;
                    let pan = self.rng.next_bipolar() * scatter;
                    crk_in_l = spike * (0.5 * (1.0 - pan));
                    crk_in_r = spike * (0.5 * (1.0 + pan));
                }
            }
            let crk_l = self.crackle_svf_l.process(crk_in_l, 4200.0, 3.2, SvfMode::Bp12, self.sr) * crackle_amt;
            let crk_r = self.crackle_svf_r.process(crk_in_r, 4700.0, 3.2, SvfMode::Bp12, self.sr) * crackle_amt;

            let dry_l = d_l * drop_lvl * 0.65 + bed_l * 0.60 + crk_l * 0.85;
            let dry_r = d_r * drop_lvl * 0.65 + bed_r * 0.60 + crk_r * 0.85;

            // Diffuse octave-shimmer reverb tank
            let mono = 0.5 * (dry_l + dry_r);
            let mut diff = self.shim_ap[0].process(mono, 0.66);
            diff = self.shim_ap[1].process(diff, 0.62);
            diff = self.shim_ap[2].process(diff, 0.58);
            diff = self.shim_ap[3].process(diff, 0.54);

            // Octave-up pitch shimmer tap (reads circular tank at 2x speed with Hann crossfade)
            self.shim_read_pos += 2.0;
            if self.shim_read_pos >= SHIMMER_BUF_LEN as f32 {
                self.shim_read_pos -= SHIMMER_BUF_LEN as f32;
            }
            let phase_a = self.shim_read_pos / SHIMMER_BUF_LEN as f32;
            let win_a = 0.5 - 0.5 * (phase_a * TAU).cos();
            let pos_b = (self.shim_read_pos + (SHIMMER_BUF_LEN as f32 * 0.5)) % SHIMMER_BUF_LEN as f32;
            let win_b = 1.0 - win_a;

            let oct_l = read_linear_ring(&self.shim_buf_l, self.shim_read_pos) * win_a
                + read_linear_ring(&self.shim_buf_l, pos_b) * win_b;
            let oct_r = read_linear_ring(&self.shim_buf_r, self.shim_read_pos) * win_a
                + read_linear_ring(&self.shim_buf_r, pos_b) * win_b;

            let d_l = self.shim_buf_l[(self.shim_idx.wrapping_sub(3191)) & SHIMMER_BUF_MASK];
            let d_r = self.shim_buf_r[(self.shim_idx.wrapping_sub(3779)) & SHIMMER_BUF_MASK];

            let fb_l = 0.68 * d_r + 0.32 * oct_r;
            let fb_r = 0.68 * d_l + 0.32 * oct_l;
            self.shim_lp_l = (1.0 - shim_lp_a) * fb_l + shim_lp_a * self.shim_lp_l;
            self.shim_lp_r = (1.0 - shim_lp_a) * fb_r + shim_lp_a * self.shim_lp_r;

            let tank_fb = (0.35 + 0.52 * shim_dec).min(0.88);
            self.shim_buf_l[self.shim_idx] = (diff + self.shim_lp_l * tank_fb).tanh();
            self.shim_buf_r[self.shim_idx] = (-diff + self.shim_lp_r * tank_fb).tanh();
            self.shim_idx = (self.shim_idx + 1) & SHIMMER_BUF_MASK;

            let wet_l = self.dc_l.process(dry_l * (1.0 - shim_mix * 0.4) + self.shim_lp_l * shim_mix);
            let wet_r = self.dc_r.process(dry_r * (1.0 - shim_mix * 0.4) + self.shim_lp_r * shim_mix);

            out_l[i] = soft_limit(wet_l * master_gain);
            out_r[i] = soft_limit(wet_r * master_gain);
        }
    }
}

// ============================================================================
// 3. SYMP Syncop — Polyrhythmic Euclidean Groove Synthesizer
// ============================================================================

pub const SYNCOP_PARAM_COUNT: usize = 15;
pub const SYNCOP_PRESET_COUNT: usize = 10;

pub mod syncop_param {
    pub const TEMPO_BPM: u32 = 0;
    pub const STEPS_N: u32 = 1;
    pub const HITS_K: u32 = 2;
    pub const ROTATION: u32 = 3;
    pub const SWING: u32 = 4;
    pub const MELODY_SPREAD: u32 = 5;
    pub const FM_INDEX: u32 = 6;
    pub const FM_RATIO: u32 = 7;
    pub const PLUCK_DECAY_MS: u32 = 8;
    pub const CUTOFF_HZ: u32 = 9;
    pub const RESONANCE: u32 = 10;
    pub const DRIVE: u32 = 11;
    pub const DELAY_MIX: u32 = 12;
    pub const DELAY_FB: u32 = 13;
    pub const MASTER_GAIN_DB: u32 = 14;
}

static SYNCOP_PARAM_SPECS: [ParamSpec; SYNCOP_PARAM_COUNT] = [
    ParamSpec::new(0, "Tempo", "Rhythm", 60.0, 220.0, 124.0, "BPM", false),
    ParamSpec::new(1, "Steps (N)", "Rhythm", 2.0, 32.0, 16.0, "", true),
    ParamSpec::new(2, "Hits (K)", "Rhythm", 1.0, 32.0, 7.0, "", true),
    ParamSpec::new(3, "Rotation", "Rhythm", 0.0, 31.0, 0.0, "", true),
    ParamSpec::new(4, "Swing", "Rhythm", 0.50, 0.72, 0.54, "", false),
    ParamSpec::new(5, "Melody Spread", "Pitch", 0.0, 1.0, 0.55, "", false),
    ParamSpec::new(6, "FM Index", "Voice", 0.0, 6.0, 2.2, "", false),
    ParamSpec::new(7, "FM Ratio", "Voice", 0.5, 7.0, 2.0, "x", false),
    ParamSpec::new(8, "Pluck Decay", "Voice", 25.0, 1200.0, 180.0, "ms", false),
    ParamSpec::new(9, "Filter Cutoff", "Filter", 120.0, 14000.0, 3200.0, "Hz", false),
    ParamSpec::new(10, "Resonance", "Filter", 0.5, 10.0, 2.4, "Q", false),
    ParamSpec::new(11, "Drive", "Filter", 1.0, 4.0, 1.5, "x", false),
    ParamSpec::new(12, "Ping-Pong Mix", "Delay", 0.0, 0.70, 0.30, "", false),
    ParamSpec::new(13, "Ping-Pong FB", "Delay", 0.0, 0.82, 0.44, "", false),
    ParamSpec::new(14, "Master Gain", "Out", -18.0, 6.0, 0.0, "dB", false),
];

#[derive(Clone, Copy)]
struct SyncopPreset {
    meta: PresetMeta,
    params: [f32; SYNCOP_PARAM_COUNT],
}

static SYNCOP_PRESETS: [SyncopPreset; SYNCOP_PRESET_COUNT] = [
    SyncopPreset {
        meta: PresetMeta { index: 0, name: "Tresillo 3/8 Groove", category: "Groove", author: "SYMP Factory" },
        params: [122.0, 8.0, 3.0, 0.0, 0.54, 0.45, 2.1, 2.0, 190.0, 2800.0, 2.6, 1.6, 0.32, 0.46, 0.0],
    },
    SyncopPreset {
        meta: PresetMeta { index: 1, name: "Cinquillo 5/8 Pluck", category: "Groove", author: "SYMP Factory" },
        params: [128.0, 8.0, 5.0, 1.0, 0.56, 0.62, 1.6, 3.0, 145.0, 3600.0, 2.2, 1.4, 0.28, 0.40, 0.0],
    },
    SyncopPreset {
        meta: PresetMeta { index: 2, name: "Polyrhythm 7/16 FM", category: "Polyrhythm", author: "SYMP Factory" },
        params: [132.0, 16.0, 7.0, 2.0, 0.52, 0.78, 3.4, 2.5, 160.0, 4200.0, 3.2, 1.8, 0.38, 0.54, 0.0],
    },
    SyncopPreset {
        meta: PresetMeta { index: 3, name: "Afro-Cuban 5/12 Bell", category: "Percussive", author: "SYMP Factory" },
        params: [118.0, 12.0, 5.0, 0.0, 0.50, 0.35, 4.8, 3.5, 240.0, 6200.0, 1.8, 1.3, 0.26, 0.36, 0.0],
    },
    SyncopPreset {
        meta: PresetMeta { index: 4, name: "Acid 11/16 Syncopate", category: "Acid", author: "SYMP Factory" },
        params: [136.0, 16.0, 11.0, 3.0, 0.55, 0.50, 0.9, 1.0, 130.0, 1450.0, 6.8, 3.2, 0.34, 0.50, 0.0],
    },
    SyncopPreset {
        meta: PresetMeta { index: 5, name: "Bossa 5/16 Marimba", category: "Mallet", author: "SYMP Factory" },
        params: [112.0, 16.0, 5.0, 0.0, 0.53, 0.70, 2.6, 4.0, 220.0, 3100.0, 1.2, 1.2, 0.36, 0.44, 0.0],
    },
    SyncopPreset {
        meta: PresetMeta { index: 6, name: "Hypnotic 9/16 Ping-Pong", category: "Hypnotic", author: "SYMP Factory" },
        params: [126.0, 16.0, 9.0, 4.0, 0.58, 0.85, 2.0, 1.5, 175.0, 2600.0, 3.6, 1.7, 0.52, 0.68, 0.0],
    },
    SyncopPreset {
        meta: PresetMeta { index: 7, name: "Broken Beat 7/12", category: "Broken", author: "SYMP Factory" },
        params: [130.0, 12.0, 7.0, 5.0, 0.64, 0.60, 2.9, 2.0, 150.0, 2200.0, 4.2, 2.3, 0.30, 0.42, 0.0],
    },
    SyncopPreset {
        meta: PresetMeta { index: 8, name: "Minimal 4/11 Pulse", category: "Minimal", author: "SYMP Factory" },
        params: [124.0, 11.0, 4.0, 2.0, 0.50, 0.40, 1.4, 2.0, 310.0, 1900.0, 3.0, 1.5, 0.44, 0.60, 0.0],
    },
    SyncopPreset {
        meta: PresetMeta { index: 9, name: "Hyper 13/16 Glitch", category: "Experimental", author: "SYMP Factory" },
        params: [152.0, 16.0, 13.0, 1.0, 0.52, 0.95, 5.2, 5.5, 95.0, 5400.0, 4.8, 2.6, 0.42, 0.58, -0.5],
    },
];

const SYNCOP_VOICES: usize = 4;
const SYNCOP_DELAY_LEN: usize = 65_536;
const SYNCOP_DELAY_MASK: usize = SYNCOP_DELAY_LEN - 1;

#[derive(Debug, Clone, Copy)]
struct SyncopVoice {
    active: bool,
    car_phase: f32,
    mod_phase: f32,
    freq: f32,
    amp_env: f32,
    fm_env: f32,
    filt_env: f32,
    vel: f32,
    pan: f32,
    svf: CytomicSvf,
}

impl SyncopVoice {
    const fn new() -> Self {
        Self {
            active: false,
            car_phase: 0.0,
            mod_phase: 0.0,
            freq: 220.0,
            amp_env: 0.0,
            fm_env: 0.0,
            filt_env: 0.0,
            vel: 0.0,
            pan: 0.0,
            svf: CytomicSvf::new(),
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.car_phase = 0.0;
        self.mod_phase = 0.0;
        self.amp_env = 0.0;
        self.fm_env = 0.0;
        self.filt_env = 0.0;
        self.svf.clear();
    }
}

/// Pure O(1) Bjorklund maximally-even Euclidean rhythm hit test.
#[inline]
fn euclidean_hit(step: u32, n: u32, k: u32, rot: u32) -> bool {
    let n = n.max(1);
    let k = k.clamp(1, n);
    let s = (step + rot) % n;
    ((s * k) % n) < k
}

/// Syncopated Polyrhythmic Euclidean Groove Synthesizer with Dual FM/Analog Pluck
/// Voices, Resonant 24 dB Filter, and Tempo-Synced Stereo Ping-Pong Delay.
pub struct SympSyncopEngine {
    sr: f32,
    params: [f32; SYNCOP_PARAM_COUNT],

    voices: [SyncopVoice; SYNCOP_VOICES],
    next_voice: usize,
    held_notes: [u8; 4],
    held_count: usize,
    root_note: u8,
    gate_vel: f32,

    // Euclidean sequencer clock
    step_idx: u32,
    step_timer: f32,
    hit_counter: u32,

    // Stereo ping-pong delay & bus drive
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
    del_l: Box<[f32]>,
    del_r: Box<[f32]>,
    del_idx: usize,
    del_lp_l: f32,
    del_lp_r: f32,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,

    cutoff_smooth: Smoother,
}

impl SympSyncopEngine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let p0 = SYNCOP_PRESETS[0].params;
        let mut eng = Self {
            sr,
            params: p0,
            voices: [SyncopVoice::new(); SYNCOP_VOICES],
            next_voice: 0,
            held_notes: [48, 55, 60, 63],
            held_count: 0,
            root_note: 48,
            gate_vel: 0.9,
            step_idx: 0,
            step_timer: 0.0,
            hit_counter: 0,
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
            del_l: vec![0.0_f32; SYNCOP_DELAY_LEN].into_boxed_slice(),
            del_r: vec![0.0_f32; SYNCOP_DELAY_LEN].into_boxed_slice(),
            del_idx: 0,
            del_lp_l: 0.0,
            del_lp_r: 0.0,
            dc_l: SrDcBlocker::new(sr, 18.0),
            dc_r: SrDcBlocker::new(sr, 18.0),
            cutoff_smooth: Smoother::new(p0[syncop_param::CUTOFF_HZ as usize], 8.0, sr),
        };
        eng.load_preset(0);
        eng
    }

    fn trigger_step(&mut self, force_hit: bool) {
        let n = self.params[syncop_param::STEPS_N as usize].round() as u32;
        let k = self.params[syncop_param::HITS_K as usize].round() as u32;
        let rot = self.params[syncop_param::ROTATION as usize].round() as u32;
        let spread = self.params[syncop_param::MELODY_SPREAD as usize];

        let is_hit = force_hit || euclidean_hit(self.step_idx, n, k, rot);
        if is_hit {
            // Complementary polyrhythmic accent lane
            let n2 = n.saturating_sub(1).max(2);
            let k2 = (k / 2).max(1);
            let accent = euclidean_hit(self.step_idx, n2, k2, rot);

            // Choose note from held chord or pentatonic spread offsets
            const MELODY_OFFSETS: [i32; 8] = [0, 7, 12, 3, 10, 5, 12, 7];
            let base_note = if self.held_count > 0 {
                self.held_notes[(self.hit_counter as usize) % self.held_count] as i32
            } else {
                self.root_note as i32
            };
            let semi_jump = if spread > 0.05 {
                let raw = MELODY_OFFSETS[(self.hit_counter as usize) & 7];
                if accent && spread > 0.45 {
                    raw
                } else if spread > 0.70 {
                    raw / 2
                } else {
                    0
                }
            } else {
                0
            };
            let midi_note = (base_note + semi_jump).clamp(24, 108) as f32;

            let v = &mut self.voices[self.next_voice];
            self.next_voice = (self.next_voice + 1) % SYNCOP_VOICES;
            v.active = true;
            v.car_phase = 0.0;
            v.mod_phase = 0.0;
            v.freq = midi_note_to_hz(midi_note);
            v.amp_env = 1.0;
            v.fm_env = 1.0;
            v.filt_env = if accent { 1.0 } else { 0.65 };
            v.vel = self.gate_vel * if accent { 1.0 } else { 0.76 };
            v.pan = if (self.hit_counter & 1) == 0 { -0.28 } else { 0.28 } * spread;
            v.svf.clear();

            self.hit_counter = self.hit_counter.wrapping_add(1);
        }

        self.step_idx = (self.step_idx + 1) % n.max(1);
    }

    #[inline]
    fn step_duration_samples(&self, step: u32) -> f32 {
        let bpm = self.params[syncop_param::TEMPO_BPM as usize].clamp(60.0, 220.0);
        let swing = self.params[syncop_param::SWING as usize].clamp(0.50, 0.72);
        let sixteenth = (60.0 / bpm) * 0.25 * self.sr;
        if (step & 1) == 0 {
            sixteenth * 2.0 * swing
        } else {
            sixteenth * 2.0 * (1.0 - swing)
        }
    }
}

impl SympInstrument for SympSyncopEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.syncop"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Euclid"
    }

    fn category(&self) -> &'static str {
        "Generative"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &SYNCOP_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        self.params.get(id as usize).copied().unwrap_or(0.0)
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < SYNCOP_PARAM_COUNT {
            let v = SYNCOP_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = v;
            if id == syncop_param::CUTOFF_HZ {
                self.cutoff_smooth.set_target(v);
            }
        }
    }

    fn preset_count(&self) -> usize {
        SYNCOP_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        SYNCOP_PRESETS[index.min(SYNCOP_PRESET_COUNT - 1)].meta
    }

    fn load_preset(&mut self, index: usize) {
        let p = &SYNCOP_PRESETS[index.min(SYNCOP_PRESET_COUNT - 1)];
        self.params = p.params;
        self.cutoff_smooth.reset(self.params[syncop_param::CUTOFF_HZ as usize]);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.dc_l.set_sample_rate(self.sr, 18.0);
        self.dc_r.set_sample_rate(self.sr, 18.0);
        self.cutoff_smooth.set_time_ms(8.0, self.sr);
    }

    fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.next_voice = 0;
        self.held_notes = [48, 55, 60, 63];
        self.held_count = 0;
        self.root_note = 48;
        self.gate_vel = 0.9;
        self.step_idx = 0;
        self.step_timer = 0.0;
        self.hit_counter = 0;
        self.sat_l.clear();
        self.sat_r.clear();
        self.del_l.fill(0.0);
        self.del_r.fill(0.0);
        self.del_idx = 0;
        self.del_lp_l = 0.0;
        self.del_lp_r = 0.0;
        self.dc_l.clear();
        self.dc_r.clear();
        self.cutoff_smooth.reset(self.params[syncop_param::CUTOFF_HZ as usize]);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;

        let bpm = self.params[syncop_param::TEMPO_BPM as usize];
        let fm_index = self.params[syncop_param::FM_INDEX as usize];
        let fm_ratio = self.params[syncop_param::FM_RATIO as usize];
        let pluck_dec_ms = self.params[syncop_param::PLUCK_DECAY_MS as usize];
        let reso = self.params[syncop_param::RESONANCE as usize];
        let drive = self.params[syncop_param::DRIVE as usize];
        let del_mix = self.params[syncop_param::DELAY_MIX as usize];
        let del_fb = self.params[syncop_param::DELAY_FB as usize];
        let master_gain = db_to_lin(self.params[syncop_param::MASTER_GAIN_DB as usize]);

        let amp_dec_c = one_pole_coeff(pluck_dec_ms, self.sr);
        let fm_dec_c = one_pole_coeff((pluck_dec_ms * 0.32).max(8.0), self.sr);
        let filt_dec_c = one_pole_coeff((pluck_dec_ms * 0.55).max(12.0), self.sr);
        let del_lp_a = lp_coeff_hz(4400.0, self.sr);

        // Dotted-eighth left, quarter-note right ping-pong
        let beat_samps = (60.0 / bpm) * self.sr;
        let del_samps_l = (beat_samps * 0.75).clamp(32.0, (SYNCOP_DELAY_LEN - 8) as f32);
        let del_samps_r = (beat_samps * 0.50).clamp(32.0, (SYNCOP_DELAY_LEN - 8) as f32);

        for i in 0..frames {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= i {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => {
                        self.root_note = note;
                        self.gate_vel = velocity.clamp(0.1, 1.0);
                        if self.held_count < 4 && !self.held_notes[..self.held_count].contains(&note) {
                            self.held_notes[self.held_count] = note;
                            self.held_count += 1;
                        } else if self.held_count == 4 {
                            self.held_notes[3] = note;
                        }
                        if self.held_count == 1 {
                            self.step_idx = 0;
                            self.step_timer = self.step_duration_samples(0);
                            self.trigger_step(true);
                        }
                    }
                    SympEventKind::NoteOff { note } => {
                        if let Some(pos) = self.held_notes[..self.held_count].iter().position(|&n| n == note) {
                            for j in pos..self.held_count - 1 {
                                self.held_notes[j] = self.held_notes[j + 1];
                            }
                            self.held_count -= 1;
                        }
                    }
                    _ => {}
                }
                ev_idx += 1;
            }

            // Advance Euclidean step clock while any note is held
            if self.held_count > 0 {
                self.step_timer -= 1.0;
                if self.step_timer <= 0.0 {
                    let dur = self.step_duration_samples(self.step_idx);
                    self.step_timer += dur.max(32.0);
                    self.trigger_step(false);
                }
            }

            let base_cut = self.cutoff_smooth.next();
            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }
                let dt = (v.freq / self.sr).clamp(1e-5, 0.44);
                let mod_dt = (v.freq * fm_ratio / self.sr).clamp(1e-5, 0.44);

                // Dual FM + analog sawtooth pluck hybrid
                let mod_sig = (v.mod_phase * TAU).sin() * fm_index * v.fm_env;
                let fm_car = ((v.car_phase * TAU) + mod_sig).sin();
                let mut saw = 2.0 * v.car_phase - 1.0;
                saw -= poly_blep(v.car_phase, dt);
                let raw = 0.65 * fm_car + 0.35 * saw;

                let fc = (base_cut * (0.45 + 2.4 * v.filt_env)).clamp(60.0, self.sr * 0.43);
                let filt = v.svf.process(raw, fc, reso, SvfMode::Lp24, self.sr);
                let sample = filt * v.amp_env * v.vel;

                sum_l += sample * (0.5 * (1.0 - v.pan));
                sum_r += sample * (0.5 * (1.0 + v.pan));

                v.car_phase += dt;
                if v.car_phase >= 1.0 {
                    v.car_phase -= 1.0;
                }
                v.mod_phase += mod_dt;
                if v.mod_phase >= 1.0 {
                    v.mod_phase -= 1.0;
                }
                v.amp_env *= amp_dec_c;
                v.fm_env *= fm_dec_c;
                v.filt_env *= filt_dec_c;
                if v.amp_env < 1e-4 {
                    v.active = false;
                }
            }

            let dry_l = self.sat_l.process(sum_l * drive);
            let dry_r = self.sat_r.process(sum_r * drive);

            // Tempo-synced stereo ping-pong delay
            let tap_l = read_hermite_pow2(&self.del_l, self.del_idx, del_samps_l, SYNCOP_DELAY_MASK);
            let tap_r = read_hermite_pow2(&self.del_r, self.del_idx, del_samps_r, SYNCOP_DELAY_MASK);
            self.del_lp_l = (1.0 - del_lp_a) * tap_l + del_lp_a * self.del_lp_l;
            self.del_lp_r = (1.0 - del_lp_a) * tap_r + del_lp_a * self.del_lp_r;

            self.del_l[self.del_idx] = (dry_l + self.del_lp_r * del_fb).tanh();
            self.del_r[self.del_idx] = (dry_r + self.del_lp_l * del_fb).tanh();
            self.del_idx = (self.del_idx + 1) & SYNCOP_DELAY_MASK;

            let wl = self.dc_l.process(dry_l * (1.0 - del_mix * 0.4) + self.del_lp_l * del_mix);
            let wr = self.dc_r.process(dry_r * (1.0 - del_mix * 0.4) + self.del_lp_r * del_mix);

            out_l[i] = soft_limit(wl * master_gain);
            out_r[i] = soft_limit(wr * master_gain);
        }
    }
}

// ============================================================================
// 4. SYMP Rewind — Tape Stop, Vinyl Brake, Stutter Slice & Glitch Reverse
// ============================================================================

pub const REWIND_PARAM_COUNT: usize = 12;
pub const REWIND_PRESET_COUNT: usize = 10;
pub const REWIND_BUF_LEN: usize = 96_000;

pub mod rewind_param {
    pub const MODE: u32 = 0;
    pub const ENGAGE: u32 = 1;
    pub const BRAKE_TIME_MS: u32 = 2;
    pub const BRAKE_CURVE: u32 = 3;
    pub const TEMPO_BPM: u32 = 4;
    pub const SLICE_DIV: u32 = 5;
    pub const REVERSE_SPEED: u32 = 6;
    pub const GLITCH_AMT: u32 = 7;
    pub const CROSSFADE_MS: u32 = 8;
    pub const TAPE_WARMTH: u32 = 9;
    pub const DRY_WET: u32 = 10;
    pub const MASTER_GAIN_DB: u32 = 11;
}

static REWIND_PARAM_SPECS: [ParamSpec; REWIND_PARAM_COUNT] = [
    ParamSpec::new(0, "Mode", "Core", 0.0, 3.0, 0.0, "", true),
    ParamSpec::new(1, "Engage", "Core", 0.0, 1.0, 1.0, "", true),
    ParamSpec::new(2, "Brake Time", "Tape", 40.0, 1800.0, 420.0, "ms", false),
    ParamSpec::new(3, "Brake Curve", "Tape", 0.2, 3.0, 1.4, "", false),
    ParamSpec::new(4, "Tempo", "Sync", 60.0, 220.0, 124.0, "BPM", false),
    ParamSpec::new(5, "Slice Division", "Stutter", 0.0, 3.0, 2.0, "", true),
    ParamSpec::new(6, "Reverse Speed", "Reverse", 0.25, 2.0, 1.0, "x", false),
    ParamSpec::new(7, "Glitch Amount", "Glitch", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(8, "Crossfade", "Loop", 1.0, 35.0, 6.0, "ms", false),
    ParamSpec::new(9, "Tape Warmth", "Tone", 0.0, 1.0, 0.38, "", false),
    ParamSpec::new(10, "Dry / Wet", "Mix", 0.0, 1.0, 0.85, "", false),
    ParamSpec::new(11, "Master Gain", "Out", -18.0, 6.0, 0.0, "dB", false),
];

#[derive(Clone, Copy)]
struct RewindPreset {
    meta: PresetMeta,
    params: [f32; REWIND_PARAM_COUNT],
}

static REWIND_PRESETS: [RewindPreset; REWIND_PRESET_COUNT] = [
    RewindPreset {
        meta: PresetMeta { index: 0, name: "Classic Vinyl Brake", category: "Tape Stop", author: "SYMP Factory" },
        params: [0.0, 1.0, 380.0, 1.5, 120.0, 1.0, 1.0, 0.0, 6.0, 0.42, 0.90, 0.0],
    },
    RewindPreset {
        meta: PresetMeta { index: 1, name: "Heavy Platter Stop", category: "Tape Stop", author: "SYMP Factory" },
        params: [0.0, 1.0, 950.0, 2.2, 118.0, 0.0, 1.0, 0.05, 10.0, 0.65, 0.92, 0.0],
    },
    RewindPreset {
        meta: PresetMeta { index: 2, name: "Turntable Spin-Up", category: "Spin-Up", author: "SYMP Factory" },
        params: [1.0, 1.0, 480.0, 1.3, 124.0, 1.0, 1.0, 0.0, 6.0, 0.35, 0.88, 0.0],
    },
    RewindPreset {
        meta: PresetMeta { index: 3, name: "Eighth-Note Stutter", category: "Stutter", author: "SYMP Factory" },
        params: [2.0, 1.0, 320.0, 1.0, 126.0, 1.0, 1.0, 0.12, 5.0, 0.25, 0.85, 0.0],
    },
    RewindPreset {
        meta: PresetMeta { index: 4, name: "Sixteenth Glitch Roll", category: "Stutter", author: "SYMP Factory" },
        params: [2.0, 1.0, 240.0, 1.2, 132.0, 2.0, 1.0, 0.52, 4.0, 0.30, 0.88, 0.0],
    },
    RewindPreset {
        meta: PresetMeta { index: 5, name: "Hyper 32nd Ratchet", category: "Stutter", author: "SYMP Factory" },
        params: [2.0, 1.0, 180.0, 1.0, 140.0, 3.0, 1.0, 0.38, 2.5, 0.32, 0.85, 0.0],
    },
    RewindPreset {
        meta: PresetMeta { index: 6, name: "Smooth Reverse Echo", category: "Reverse", author: "SYMP Factory" },
        params: [3.0, 1.0, 420.0, 1.0, 120.0, 1.0, 1.0, 0.08, 12.0, 0.40, 0.82, 0.0],
    },
    RewindPreset {
        meta: PresetMeta { index: 7, name: "Double-Speed Backspin", category: "Reverse", author: "SYMP Factory" },
        params: [3.0, 1.0, 300.0, 1.0, 128.0, 2.0, 1.85, 0.22, 8.0, 0.48, 0.86, 0.0],
    },
    RewindPreset {
        meta: PresetMeta { index: 8, name: "Half-Speed Dream Reverse", category: "Reverse", author: "SYMP Factory" },
        params: [3.0, 1.0, 600.0, 1.0, 110.0, 0.0, 0.50, 0.10, 16.0, 0.55, 0.84, 0.0],
    },
    RewindPreset {
        meta: PresetMeta { index: 9, name: "Broken Cassette Glitch", category: "Glitch", author: "SYMP Factory" },
        params: [3.0, 1.0, 280.0, 1.8, 136.0, 2.0, 1.25, 0.88, 5.0, 0.78, 0.90, 0.0],
    },
];

/// Real-time Tape Stop, Vinyl Brake, Stutter-Repeat Slice, and Glitch Reverse Looper
/// backed by a pre-allocated 96,000-sample stereo circular buffer.
pub struct SympRewind {
    sr: f32,
    params: [f32; REWIND_PARAM_COUNT],

    buf_l: Box<[f32]>,
    buf_r: Box<[f32]>,
    write_idx: usize,
    read_pos_l: f32,
    read_pos_r: f32,
    phase: f32,
    slice_start: f32,
    slice_cursor: f32,
    was_engaged: bool,

    lp_l: f32,
    lp_r: f32,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,

    mix_smooth: Smoother,
    rng: DetRng,
}

impl SympRewind {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let p0 = REWIND_PRESETS[0].params;
        let mut fx = Self {
            sr,
            params: p0,
            buf_l: vec![0.0_f32; REWIND_BUF_LEN].into_boxed_slice(),
            buf_r: vec![0.0_f32; REWIND_BUF_LEN].into_boxed_slice(),
            write_idx: 0,
            read_pos_l: 0.0,
            read_pos_r: 0.0,
            phase: 0.0,
            slice_start: 0.0,
            slice_cursor: 0.0,
            was_engaged: false,
            lp_l: 0.0,
            lp_r: 0.0,
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
            mix_smooth: Smoother::new(p0[rewind_param::DRY_WET as usize], 8.0, sr),
            rng: DetRng::new(0x5233_5731_4E44_0096),
        };
        fx.load_preset(0);
        fx
    }

    #[inline]
    fn slice_len_samples(&self) -> f32 {
        let bpm = self.params[rewind_param::TEMPO_BPM as usize].clamp(60.0, 220.0);
        let div = self.params[rewind_param::SLICE_DIV as usize].round() as u8;
        let beats = match div {
            0 => 1.0,    // 1/4
            1 => 0.5,    // 1/8
            2 => 0.25,   // 1/16
            _ => 0.125,  // 1/32
        };
        let samps = (60.0 / bpm) * beats * self.sr;
        samps.clamp(128.0, (REWIND_BUF_LEN / 2) as f32)
    }

    #[inline]
    fn wrap_pos(pos: f32) -> f32 {
        let len = REWIND_BUF_LEN as f32;
        let mut p = pos % len;
        if p < 0.0 {
            p += len;
        }
        p
    }
}

impl SympEffect for SympRewind {
    fn effect_id(&self) -> &'static str {
        "org.symp.fx.rewind"
    }

    fn display_name(&self) -> &'static str {
        "SYMP TapeBrake"
    }

    fn category(&self) -> &'static str {
        "Time FX"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &REWIND_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        self.params.get(id as usize).copied().unwrap_or(0.0)
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < REWIND_PARAM_COUNT {
            let v = REWIND_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = v;
            if id == rewind_param::DRY_WET {
                self.mix_smooth.set_target(v);
            }
        }
    }

    fn preset_count(&self) -> usize {
        REWIND_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        REWIND_PRESETS[index.min(REWIND_PRESET_COUNT - 1)].meta
    }

    fn load_preset(&mut self, index: usize) {
        let p = &REWIND_PRESETS[index.min(REWIND_PRESET_COUNT - 1)];
        self.params = p.params;
        self.mix_smooth.reset(self.params[rewind_param::DRY_WET as usize]);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.dc_l.set_sample_rate(self.sr, 16.0);
        self.dc_r.set_sample_rate(self.sr, 16.0);
        self.mix_smooth.set_time_ms(8.0, self.sr);
    }

    fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.read_pos_l = 0.0;
        self.read_pos_r = 0.0;
        self.phase = 0.0;
        self.slice_start = 0.0;
        self.slice_cursor = 0.0;
        self.was_engaged = false;
        self.lp_l = 0.0;
        self.lp_r = 0.0;
        self.sat_l.clear();
        self.sat_r.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.mix_smooth.reset(self.params[rewind_param::DRY_WET as usize]);
        self.rng = DetRng::new(0x5233_5731_4E44_0096);
    }

    fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        let frames = l.len().min(r.len());
        let mode = self.params[rewind_param::MODE as usize].round() as u8;
        let engaged = self.params[rewind_param::ENGAGE as usize] >= 0.5;
        let brake_samps = (self.params[rewind_param::BRAKE_TIME_MS as usize] * 0.001 * self.sr).max(64.0);
        let curve = self.params[rewind_param::BRAKE_CURVE as usize];
        let rev_speed = self.params[rewind_param::REVERSE_SPEED as usize];
        let glitch_amt = self.params[rewind_param::GLITCH_AMT as usize];
        let xfade_samps = (self.params[rewind_param::CROSSFADE_MS as usize] * 0.001 * self.sr).clamp(16.0, 2048.0);
        let warmth = self.params[rewind_param::TAPE_WARMTH as usize];
        let master_gain = db_to_lin(self.params[rewind_param::MASTER_GAIN_DB as usize]);
        let slice_len = self.slice_len_samples();

        for i in 0..frames {
            let dry_l = l[i];
            let dry_r = r[i];

            // Always continuously record stereo input into circular 96k buffer
            self.buf_l[self.write_idx] = dry_l;
            self.buf_r[self.write_idx] = dry_r;

            let mix = self.mix_smooth.next();

            if engaged && !self.was_engaged {
                self.phase = 0.0;
                self.read_pos_l = self.write_idx as f32;
                self.read_pos_r = self.write_idx as f32;
                self.slice_start = Self::wrap_pos(self.write_idx as f32 - slice_len);
                self.slice_cursor = 0.0;
                self.was_engaged = true;
            } else if !engaged {
                self.was_engaged = false;
            }

            let mut wet_l = dry_l;
            let mut wet_r = dry_r;
            let mut eff_speed = 1.0_f32;

            if engaged {
                match mode {
                    0 => {
                        // Tape Stop: smooth pitch-dropping deceleration from 1.0 -> 0.02
                        self.phase += 1.0 / brake_samps;
                        if self.phase >= 1.0 {
                            self.phase = 0.0;
                            self.read_pos_l = self.write_idx as f32;
                            self.read_pos_r = self.write_idx as f32;
                        }
                        let speed = (1.0 - self.phase).max(0.0).powf(curve).max(0.02);
                        eff_speed = speed;
                        self.read_pos_l = Self::wrap_pos(self.read_pos_l + speed);
                        self.read_pos_r = Self::wrap_pos(self.read_pos_r + speed);

                        // Edge de-click window at cycle boundaries
                        let edge = ((self.phase * brake_samps) / xfade_samps).min(1.0)
                            * (((1.0 - self.phase) * brake_samps) / xfade_samps).min(1.0);
                        let win = 0.5 - 0.5 * (edge * PI).cos();
                        wet_l = read_linear_ring(&self.buf_l, self.read_pos_l) * win + dry_l * (1.0 - win);
                        wet_r = read_linear_ring(&self.buf_r, self.read_pos_r) * win + dry_r * (1.0 - win);
                    }
                    1 => {
                        // Vinyl Spin-Up: accelerates smoothly from 0.08 -> 1.0
                        self.phase += 1.0 / brake_samps;
                        if self.phase >= 1.0 {
                            self.phase = 0.0;
                            self.read_pos_l = Self::wrap_pos(self.write_idx as f32 - brake_samps * 0.45);
                            self.read_pos_r = self.read_pos_l;
                        }
                        let speed = 0.08 + 0.92 * self.phase.powf(curve);
                        eff_speed = speed;
                        self.read_pos_l = Self::wrap_pos(self.read_pos_l + speed);
                        self.read_pos_r = Self::wrap_pos(self.read_pos_r + speed);

                        let edge = ((self.phase * brake_samps) / xfade_samps).min(1.0)
                            * (((1.0 - self.phase) * brake_samps) / xfade_samps).min(1.0);
                        let win = 0.5 - 0.5 * (edge * PI).cos();
                        wet_l = read_linear_ring(&self.buf_l, self.read_pos_l) * win + dry_l * (1.0 - win);
                        wet_r = read_linear_ring(&self.buf_r, self.read_pos_r) * win + dry_r * (1.0 - win);
                    }
                    2 => {
                        // Stutter Slice Looper (1/4 .. 1/32) with optional glitch pitch stutter
                        let speed = 1.0 - glitch_amt * 0.25 * (self.slice_cursor / slice_len);
                        eff_speed = speed;
                        self.slice_cursor += speed;
                        if self.slice_cursor >= slice_len {
                            self.slice_cursor -= slice_len;
                            // Refresh captured slice periodically so audio stays alive
                            if glitch_amt > 0.2 && ((self.rng.next_u32() & 3) == 0) {
                                let jitter = self.rng.next_bipolar() * slice_len * 0.35 * glitch_amt;
                                self.slice_start = Self::wrap_pos(self.write_idx as f32 - slice_len + jitter);
                            } else {
                                self.slice_start = Self::wrap_pos(self.write_idx as f32 - slice_len);
                            }
                        }
                        let pos_l = Self::wrap_pos(self.slice_start + self.slice_cursor);
                        let pos_r = Self::wrap_pos(self.slice_start + self.slice_cursor + glitch_amt * 32.0);
                        let fade_in = (self.slice_cursor / xfade_samps).min(1.0);
                        let fade_out = ((slice_len - self.slice_cursor) / xfade_samps).min(1.0);
                        let win = 0.5 - 0.5 * (fade_in.min(fade_out) * PI).cos();
                        wet_l = read_linear_ring(&self.buf_l, pos_l) * win + dry_l * (1.0 - win) * 0.35;
                        wet_r = read_linear_ring(&self.buf_r, pos_r) * win + dry_r * (1.0 - win) * 0.35;
                    }
                    _ => {
                        // Glitch Reverse Looper: reads captured slices backwards
                        eff_speed = rev_speed;
                        self.slice_cursor += rev_speed;
                        if self.slice_cursor >= slice_len {
                            self.slice_cursor -= slice_len;
                            let jitter = if glitch_amt > 0.05 {
                                self.rng.next_bipolar() * slice_len * 0.45 * glitch_amt
                            } else {
                                0.0
                            };
                            self.slice_start = Self::wrap_pos(self.write_idx as f32 + jitter);
                        }
                        let pos_l = Self::wrap_pos(self.slice_start - self.slice_cursor);
                        let pos_r = Self::wrap_pos(self.slice_start - self.slice_cursor - glitch_amt * 48.0);
                        let fade_in = (self.slice_cursor / xfade_samps).min(1.0);
                        let fade_out = ((slice_len - self.slice_cursor) / xfade_samps).min(1.0);
                        let win = 0.5 - 0.5 * (fade_in.min(fade_out) * PI).cos();
                        wet_l = read_linear_ring(&self.buf_l, pos_l) * win + dry_l * (1.0 - win) * 0.35;
                        wet_r = read_linear_ring(&self.buf_r, pos_r) * win + dry_r * (1.0 - win) * 0.35;
                    }
                }
            }

            // Speed-linked tape-head HF rolloff + analog warmth saturation
            let head_fc = (1200.0 + 13_000.0 * eff_speed.clamp(0.05, 1.0) * (1.0 - 0.45 * warmth))
                .clamp(400.0, self.sr * 0.44);
            let lp_a = lp_coeff_hz(head_fc, self.sr);
            self.lp_l = (1.0 - lp_a) * wet_l + lp_a * self.lp_l;
            self.lp_r = (1.0 - lp_a) * wet_r + lp_a * self.lp_r;

            let drive = 1.0 + warmth * 2.4;
            let sat_l = self.dc_l.process(self.sat_l.process(self.lp_l * drive) / drive.sqrt());
            let sat_r = self.dc_r.process(self.sat_r.process(self.lp_r * drive) / drive.sqrt());

            let out_l = (dry_l * (1.0 - mix) + sat_l * mix) * master_gain;
            let out_r = (dry_r * (1.0 - mix) + sat_r * mix) * master_gain;

            l[i] = soft_limit(out_l);
            r[i] = soft_limit(out_r);

            self.write_idx += 1;
            if self.write_idx >= REWIND_BUF_LEN {
                self.write_idx = 0;
            }
        }
    }
}

// ============================================================================
// 5. SYMP SlideXY — Expressive XY Touch-Pad Performance Multi-FX (8 Programs)
// ============================================================================

pub const SLIDEXY_PARAM_COUNT: usize = 12;
pub const SLIDEXY_PRESET_COUNT: usize = 10;

pub mod slidexy_param {
    pub const PROGRAM: u32 = 0;
    pub const PAD_X: u32 = 1;
    pub const PAD_Y: u32 = 2;
    pub const PAD_TOUCH: u32 = 3;
    pub const PAD_SMOOTH_MS: u32 = 4;
    pub const RESONANCE: u32 = 5;
    pub const MOD_RATE_HZ: u32 = 6;
    pub const TEMPO_BPM: u32 = 7;
    pub const DRIVE: u32 = 8;
    pub const STEREO_WIDTH: u32 = 9;
    pub const DRY_WET: u32 = 10;
    pub const MASTER_GAIN_DB: u32 = 11;
}

static SLIDEXY_PARAM_SPECS: [ParamSpec; SLIDEXY_PARAM_COUNT] = [
    ParamSpec::new(0, "Program", "Pad", 0.0, 7.0, 0.0, "", true),
    ParamSpec::new(1, "Pad X", "Pad", 0.0, 1.0, 0.55, "", false),
    ParamSpec::new(2, "Pad Y", "Pad", 0.0, 1.0, 0.48, "", false),
    ParamSpec::new(3, "Pad Touch", "Pad", 0.0, 1.0, 1.0, "", false),
    ParamSpec::new(4, "Pad Smooth", "Pad", 2.0, 120.0, 16.0, "ms", false),
    ParamSpec::new(5, "Resonance", "Tone", 0.0, 0.92, 0.42, "", false),
    ParamSpec::new(6, "Mod Rate", "Mod", 0.1, 12.0, 1.8, "Hz", false),
    ParamSpec::new(7, "Tempo", "Sync", 60.0, 220.0, 124.0, "BPM", false),
    ParamSpec::new(8, "Drive", "Tone", 1.0, 4.0, 1.4, "x", false),
    ParamSpec::new(9, "Stereo Width", "Space", 0.0, 1.0, 0.72, "", false),
    ParamSpec::new(10, "Dry / Wet", "Mix", 0.0, 1.0, 0.78, "", false),
    ParamSpec::new(11, "Master Gain", "Out", -18.0, 6.0, 0.0, "dB", false),
];

#[derive(Clone, Copy)]
struct SlideXyPreset {
    meta: PresetMeta,
    params: [f32; SLIDEXY_PARAM_COUNT],
}

static SLIDEXY_PRESETS: [SlideXyPreset; SLIDEXY_PRESET_COUNT] = [
    SlideXyPreset {
        meta: PresetMeta { index: 0, name: "Acid Filter Echo", category: "Filter + Delay", author: "SYMP Factory" },
        params: [0.0, 0.58, 0.52, 1.0, 14.0, 0.62, 1.2, 126.0, 1.8, 0.78, 0.80, 0.0],
    },
    SlideXyPreset {
        meta: PresetMeta { index: 1, name: "Cyber Crush Comb", category: "Bitcrush + Reso", author: "SYMP Factory" },
        params: [1.0, 0.64, 0.58, 1.0, 12.0, 0.74, 2.0, 128.0, 2.2, 0.68, 0.76, 0.0],
    },
    SlideXyPreset {
        meta: PresetMeta { index: 2, name: "Stutter Pitch Up", category: "Grain Stutter", author: "SYMP Factory" },
        params: [2.0, 0.42, 0.72, 1.0, 18.0, 0.30, 1.5, 130.0, 1.4, 0.82, 0.82, 0.0],
    },
    SlideXyPreset {
        meta: PresetMeta { index: 3, name: "Jet Flanger Riser", category: "Flanger + HPF", author: "SYMP Factory" },
        params: [3.0, 0.45, 0.76, 1.0, 16.0, 0.68, 0.85, 124.0, 1.6, 0.85, 0.80, 0.0],
    },
    SlideXyPreset {
        meta: PresetMeta { index: 4, name: "Cosmic Phase Hall", category: "Phaser + Reverb", author: "SYMP Factory" },
        params: [4.0, 0.52, 0.68, 1.0, 22.0, 0.56, 0.65, 118.0, 1.2, 0.90, 0.78, 0.0],
    },
    SlideXyPreset {
        meta: PresetMeta { index: 5, name: "Dusty Tape Chorus", category: "Lo-Fi + Chorus", author: "SYMP Factory" },
        params: [5.0, 0.50, 0.64, 1.0, 20.0, 0.28, 1.4, 116.0, 1.9, 0.86, 0.80, 0.0],
    },
    SlideXyPreset {
        meta: PresetMeta { index: 6, name: "Alien Ring Echo", category: "RingMod + Echo", author: "SYMP Factory" },
        params: [6.0, 0.48, 0.55, 1.0, 14.0, 0.40, 3.2, 132.0, 1.7, 0.76, 0.74, 0.0],
    },
    SlideXyPreset {
        meta: PresetMeta { index: 7, name: "Eternal Freeze Cloud", category: "Freeze Wash", author: "SYMP Factory" },
        params: [7.0, 0.62, 0.78, 1.0, 30.0, 0.35, 0.45, 112.0, 1.3, 0.92, 0.84, 0.0],
    },
    SlideXyPreset {
        meta: PresetMeta { index: 8, name: "Dub Siren Sweep", category: "Filter + Delay", author: "SYMP Factory" },
        params: [0.0, 0.34, 0.74, 1.0, 24.0, 0.78, 2.4, 120.0, 2.5, 0.88, 0.84, 0.0],
    },
    SlideXyPreset {
        meta: PresetMeta { index: 9, name: "Glitch Shimmer Pad", category: "Freeze Wash", author: "SYMP Factory" },
        params: [7.0, 0.82, 0.66, 1.0, 28.0, 0.48, 0.90, 124.0, 1.5, 0.95, 0.82, 0.0],
    },
];

const XY_DELAY_LEN: usize = 65_536;
const XY_DELAY_MASK: usize = XY_DELAY_LEN - 1;
const XY_MOD_LEN: usize = 4096;
const XY_MOD_MASK: usize = XY_MOD_LEN - 1;

/// Expressive XY Touch-Pad Performance Multi-FX morphing across 8 creative programs.
pub struct SympSlideXY {
    sr: f32,
    params: [f32; SLIDEXY_PARAM_COUNT],

    // Smoothed XY touch coordinates
    x_smooth: Smoother,
    y_smooth: Smoother,
    touch_smooth: Smoother,
    mix_smooth: Smoother,

    // Shared multi-FX state (all pre-allocated)
    svf_l: CytomicSvf,
    svf_r: CytomicSvf,
    del_l: Box<[f32]>,
    del_r: Box<[f32]>,
    del_idx: usize,
    del_lp_l: f32,
    del_lp_r: f32,

    // Modulated delay (Flanger / Chorus / Comb Resonator)
    mod_l: Box<[f32]>,
    mod_r: Box<[f32]>,
    mod_idx: usize,
    lfo_phase: f32,

    // Grain stutter & pitch reader
    grain_phase: f32,

    // 4-stage stereo allpass phaser
    ap_z_l: [f32; 4],
    ap_z_r: [f32; 4],

    // Diffuse reverb / freeze tank
    rev_ap: [FixedAllpass; 4],
    rev_buf_l: Box<[f32]>,
    rev_buf_r: Box<[f32]>,
    rev_idx: usize,
    rev_lp_l: f32,
    rev_lp_r: f32,

    // Bitcrusher & RingMod state
    crush_cnt: f32,
    crush_hold_l: f32,
    crush_hold_r: f32,
    ring_phase: f32,

    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    rng: DetRng,
}

impl SympSlideXY {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let p0 = SLIDEXY_PRESETS[0].params;
        let sm = p0[slidexy_param::PAD_SMOOTH_MS as usize];
        let mut fx = Self {
            sr,
            params: p0,
            x_smooth: Smoother::new(p0[slidexy_param::PAD_X as usize], sm, sr),
            y_smooth: Smoother::new(p0[slidexy_param::PAD_Y as usize], sm, sr),
            touch_smooth: Smoother::new(p0[slidexy_param::PAD_TOUCH as usize], 10.0, sr),
            mix_smooth: Smoother::new(p0[slidexy_param::DRY_WET as usize], 8.0, sr),
            svf_l: CytomicSvf::new(),
            svf_r: CytomicSvf::new(),
            del_l: vec![0.0_f32; XY_DELAY_LEN].into_boxed_slice(),
            del_r: vec![0.0_f32; XY_DELAY_LEN].into_boxed_slice(),
            del_idx: 0,
            del_lp_l: 0.0,
            del_lp_r: 0.0,
            mod_l: vec![0.0_f32; XY_MOD_LEN].into_boxed_slice(),
            mod_r: vec![0.0_f32; XY_MOD_LEN].into_boxed_slice(),
            mod_idx: 0,
            lfo_phase: 0.0,
            grain_phase: 0.0,
            ap_z_l: [0.0; 4],
            ap_z_r: [0.0; 4],
            rev_ap: [
                FixedAllpass::new(1024, 181),
                FixedAllpass::new(1024, 263),
                FixedAllpass::new(1024, 389),
                FixedAllpass::new(1024, 521),
            ],
            rev_buf_l: vec![0.0_f32; 8192].into_boxed_slice(),
            rev_buf_r: vec![0.0_f32; 8192].into_boxed_slice(),
            rev_idx: 0,
            rev_lp_l: 0.0,
            rev_lp_r: 0.0,
            crush_cnt: 0.0,
            crush_hold_l: 0.0,
            crush_hold_r: 0.0,
            ring_phase: 0.0,
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
            rng: DetRng::new(0x534C_3144_3300_7788),
        };
        fx.update_sr_delays();
        fx.load_preset(0);
        fx
    }

    fn update_sr_delays(&mut self) {
        let s = (self.sr / 48_000.0).clamp(0.5, 2.0);
        self.rev_ap[0].set_delay((181.0 * s) as usize);
        self.rev_ap[1].set_delay((263.0 * s) as usize);
        self.rev_ap[2].set_delay((389.0 * s) as usize);
        self.rev_ap[3].set_delay((521.0 * s) as usize);
    }

    #[inline]
    fn process_phaser_stage(x: f32, a: f32, z: &mut f32) -> f32 {
        let y = -a * x + *z;
        *z = x + a * y;
        y
    }
}

impl SympEffect for SympSlideXY {
    fn effect_id(&self) -> &'static str {
        "org.symp.fx.slidexy"
    }

    fn display_name(&self) -> &'static str {
        "SYMP TouchPad"
    }

    fn category(&self) -> &'static str {
        "Multi-FX"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &SLIDEXY_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        self.params.get(id as usize).copied().unwrap_or(0.0)
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < SLIDEXY_PARAM_COUNT {
            let v = SLIDEXY_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = v;
            match id {
                slidexy_param::PAD_X => self.x_smooth.set_target(v),
                slidexy_param::PAD_Y => self.y_smooth.set_target(v),
                slidexy_param::PAD_TOUCH => self.touch_smooth.set_target(v),
                slidexy_param::DRY_WET => self.mix_smooth.set_target(v),
                slidexy_param::PAD_SMOOTH_MS => {
                    self.x_smooth.set_time_ms(v, self.sr);
                    self.y_smooth.set_time_ms(v, self.sr);
                }
                _ => {}
            }
        }
    }

    fn preset_count(&self) -> usize {
        SLIDEXY_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        SLIDEXY_PRESETS[index.min(SLIDEXY_PRESET_COUNT - 1)].meta
    }

    fn load_preset(&mut self, index: usize) {
        let p = &SLIDEXY_PRESETS[index.min(SLIDEXY_PRESET_COUNT - 1)];
        self.params = p.params;
        let sm = self.params[slidexy_param::PAD_SMOOTH_MS as usize];
        self.x_smooth.set_time_ms(sm, self.sr);
        self.y_smooth.set_time_ms(sm, self.sr);
        self.x_smooth.reset(self.params[slidexy_param::PAD_X as usize]);
        self.y_smooth.reset(self.params[slidexy_param::PAD_Y as usize]);
        self.touch_smooth.reset(self.params[slidexy_param::PAD_TOUCH as usize]);
        self.mix_smooth.reset(self.params[slidexy_param::DRY_WET as usize]);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        let sm = self.params[slidexy_param::PAD_SMOOTH_MS as usize];
        self.x_smooth.set_time_ms(sm, self.sr);
        self.y_smooth.set_time_ms(sm, self.sr);
        self.touch_smooth.set_time_ms(10.0, self.sr);
        self.mix_smooth.set_time_ms(8.0, self.sr);
        self.dc_l.set_sample_rate(self.sr, 16.0);
        self.dc_r.set_sample_rate(self.sr, 16.0);
        self.update_sr_delays();
    }

    fn reset(&mut self) {
        self.svf_l.clear();
        self.svf_r.clear();
        self.del_l.fill(0.0);
        self.del_r.fill(0.0);
        self.del_idx = 0;
        self.del_lp_l = 0.0;
        self.del_lp_r = 0.0;
        self.mod_l.fill(0.0);
        self.mod_r.fill(0.0);
        self.mod_idx = 0;
        self.lfo_phase = 0.0;
        self.grain_phase = 0.0;
        self.ap_z_l = [0.0; 4];
        self.ap_z_r = [0.0; 4];
        for ap in &mut self.rev_ap {
            ap.clear();
        }
        self.rev_buf_l.fill(0.0);
        self.rev_buf_r.fill(0.0);
        self.rev_idx = 0;
        self.rev_lp_l = 0.0;
        self.rev_lp_r = 0.0;
        self.crush_cnt = 0.0;
        self.crush_hold_l = 0.0;
        self.crush_hold_r = 0.0;
        self.ring_phase = 0.0;
        self.sat_l.clear();
        self.sat_r.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.x_smooth.reset(self.params[slidexy_param::PAD_X as usize]);
        self.y_smooth.reset(self.params[slidexy_param::PAD_Y as usize]);
        self.touch_smooth.reset(self.params[slidexy_param::PAD_TOUCH as usize]);
        self.mix_smooth.reset(self.params[slidexy_param::DRY_WET as usize]);
        self.rng = DetRng::new(0x534C_3144_3300_7788);
    }

    fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        let frames = l.len().min(r.len());
        let prog = self.params[slidexy_param::PROGRAM as usize].round() as u8;
        let reso = self.params[slidexy_param::RESONANCE as usize];
        let mod_rate = self.params[slidexy_param::MOD_RATE_HZ as usize];
        let bpm = self.params[slidexy_param::TEMPO_BPM as usize];
        let drive = self.params[slidexy_param::DRIVE as usize];
        let width = self.params[slidexy_param::STEREO_WIDTH as usize];
        let master_gain = db_to_lin(self.params[slidexy_param::MASTER_GAIN_DB as usize]);

        let beat_samps = (60.0 / bpm) * self.sr;
        let del_l_samps = (beat_samps * 0.75).clamp(32.0, (XY_DELAY_LEN - 8) as f32);
        let del_r_samps = (beat_samps * 0.50).clamp(32.0, (XY_DELAY_LEN - 8) as f32);
        let del_lp_a = lp_coeff_hz(4800.0, self.sr);
        let rev_lp_a = lp_coeff_hz(5500.0, self.sr);
        let rev_mask = self.rev_buf_l.len() - 1;

        for i in 0..frames {
            let dry_l = l[i];
            let dry_r = r[i];

            let x = self.x_smooth.next().clamp(0.0, 1.0);
            let y = self.y_smooth.next().clamp(0.0, 1.0);
            let touch = self.touch_smooth.next().clamp(0.0, 1.0);
            let mix = self.mix_smooth.next().clamp(0.0, 1.0) * touch;

            self.lfo_phase += mod_rate / self.sr;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }
            let lfo_s = (self.lfo_phase * TAU).sin();
            let lfo_c = (self.lfo_phase * TAU).cos();

            let (wet_l, wet_r) = match prog {
                0 => {
                    // Program 0: Filter + Delay (X = resonant LP/HP sweep, Y = ping-pong echo)
                    let fc = 85.0 * (12_000.0 / 85.0_f32).powf(x);
                    let q = 0.7 + reso * 6.5;
                    let fl = self.svf_l.process(dry_l, fc, q, SvfMode::Lp24, self.sr);
                    let fr = self.svf_r.process(dry_r, fc * (1.0 + 0.08 * width), q, SvfMode::Lp24, self.sr);

                    let tap_l = read_hermite_pow2(&self.del_l, self.del_idx, del_l_samps, XY_DELAY_MASK);
                    let tap_r = read_hermite_pow2(&self.del_r, self.del_idx, del_r_samps, XY_DELAY_MASK);
                    self.del_lp_l = (1.0 - del_lp_a) * tap_l + del_lp_a * self.del_lp_l;
                    self.del_lp_r = (1.0 - del_lp_a) * tap_r + del_lp_a * self.del_lp_r;
                    let fb = (0.15 + 0.68 * y).min(0.84);
                    self.del_l[self.del_idx] = (fl + self.del_lp_r * fb).tanh();
                    self.del_r[self.del_idx] = (fr + self.del_lp_l * fb).tanh();
                    self.del_idx = (self.del_idx + 1) & XY_DELAY_MASK;

                    (fl + self.del_lp_l * y * 0.75, fr + self.del_lp_r * y * 0.75)
                }
                1 => {
                    // Program 1: Bitcrush + Resonator (X = SR/bit reduction, Y = comb resonator pitch)
                    let decimate = 1.0 + x * 18.0;
                    self.crush_cnt += 1.0;
                    if self.crush_cnt >= decimate {
                        self.crush_cnt -= decimate;
                        let levels = (2.0_f32).powf(12.0 - x * 8.5);
                        self.crush_hold_l = (dry_l * levels).round() / levels;
                        self.crush_hold_r = (dry_r * levels).round() / levels;
                    }
                    let comb_hz = 65.0 * (900.0 / 65.0_f32).powf(y);
                    let comb_d = (self.sr / comb_hz).clamp(8.0, (XY_MOD_LEN - 8) as f32);
                    let cl = read_hermite_pow2(&self.mod_l, self.mod_idx, comb_d, XY_MOD_MASK);
                    let cr = read_hermite_pow2(&self.mod_r, self.mod_idx, comb_d * (1.0 + 0.015 * width), XY_MOD_MASK);
                    let fb = (0.25 + 0.62 * reso).min(0.86);
                    self.mod_l[self.mod_idx] = (self.crush_hold_l + cl * fb).tanh();
                    self.mod_r[self.mod_idx] = (self.crush_hold_r + cr * fb).tanh();
                    self.mod_idx = (self.mod_idx + 1) & XY_MOD_MASK;
                    (self.crush_hold_l * 0.55 + cl * 0.65, self.crush_hold_r * 0.55 + cr * 0.65)
                }
                2 => {
                    // Program 2: Grain Stutter + Pitch (X = grain size, Y = pitch shift 0.5x..2.0x)
                    self.del_l[self.del_idx] = dry_l;
                    self.del_r[self.del_idx] = dry_r;
                    let grain_samps = ((0.020 + x * 0.180) * self.sr).clamp(256.0, 16384.0);
                    let pitch_ratio = 0.5 * (4.0_f32).powf(y);
                    let rate = (1.0 - pitch_ratio) / grain_samps;
                    self.grain_phase += rate;
                    self.grain_phase -= self.grain_phase.floor();
                    let p_a = self.grain_phase;
                    let p_b = (p_a + 0.5) - (p_a + 0.5).floor();
                    let w_a = 0.5 - 0.5 * (p_a * TAU).cos();
                    let w_b = 0.5 - 0.5 * (p_b * TAU).cos();
                    let d_a = 8.0 + p_a * grain_samps;
                    let d_b = 8.0 + p_b * grain_samps;
                    let gl = read_hermite_pow2(&self.del_l, self.del_idx, d_a, XY_DELAY_MASK) * w_a
                        + read_hermite_pow2(&self.del_l, self.del_idx, d_b, XY_DELAY_MASK) * w_b;
                    let gr = read_hermite_pow2(&self.del_r, self.del_idx, d_a * (1.0 + 0.04 * width), XY_DELAY_MASK) * w_a
                        + read_hermite_pow2(&self.del_r, self.del_idx, d_b * (1.0 + 0.04 * width), XY_DELAY_MASK) * w_b;
                    self.del_idx = (self.del_idx + 1) & XY_DELAY_MASK;
                    (gl, gr)
                }
                3 => {
                    // Program 3: Flanger + HPF (X = HPF cutoff sweep, Y = jet flanger depth & feedback)
                    let hp_fc = 35.0 * (3800.0 / 35.0_f32).powf(x);
                    let q = 0.7 + reso * 4.5;
                    let hl = self.svf_l.process(dry_l, hp_fc, q, SvfMode::Hp12, self.sr);
                    let hr = self.svf_r.process(dry_r, hp_fc, q, SvfMode::Hp12, self.sr);
                    let d_l = ((0.6 + 4.8 * y * (0.5 + 0.5 * lfo_s)) * 0.001 * self.sr).clamp(4.0, (XY_MOD_LEN - 8) as f32);
                    let d_r = ((0.6 + 4.8 * y * (0.5 + 0.5 * (lfo_s * (1.0 - width) + lfo_c * width))) * 0.001 * self.sr)
                        .clamp(4.0, (XY_MOD_LEN - 8) as f32);
                    let fl = read_hermite_pow2(&self.mod_l, self.mod_idx, d_l, XY_MOD_MASK);
                    let fr = read_hermite_pow2(&self.mod_r, self.mod_idx, d_r, XY_MOD_MASK);
                    let fb = (0.15 + 0.68 * y).min(0.84);
                    self.mod_l[self.mod_idx] = (hl + fl * fb).tanh();
                    self.mod_r[self.mod_idx] = (hr + fr * fb).tanh();
                    self.mod_idx = (self.mod_idx + 1) & XY_MOD_MASK;
                    (0.65 * hl + 0.65 * fl, 0.65 * hr + 0.65 * fr)
                }
                4 => {
                    // Program 4: Phaser + Reverb (X = 4-stage allpass center, Y = diffuse reverb wash)
                    let ph_fc = (180.0 * (4500.0 / 180.0_f32).powf(x) * (1.0 + 0.35 * lfo_s)).clamp(60.0, self.sr * 0.40);
                    let t = (PI * ph_fc / self.sr).tan();
                    let a = ((t - 1.0) / (t + 1.0)).clamp(-0.95, 0.95);
                    let mut pl = dry_l;
                    let mut pr = dry_r;
                    for s in 0..4 {
                        pl = Self::process_phaser_stage(pl, a, &mut self.ap_z_l[s]);
                        pr = Self::process_phaser_stage(pr, (a + 0.04 * width).clamp(-0.95, 0.95), &mut self.ap_z_r[s]);
                    }
                    let ph_l = 0.6 * dry_l + 0.5 * pl;
                    let ph_r = 0.6 * dry_r + 0.5 * pr;

                    let mono = 0.5 * (ph_l + ph_r);
                    let mut diff = self.rev_ap[0].process(mono, 0.65);
                    diff = self.rev_ap[1].process(diff, 0.60);
                    diff = self.rev_ap[2].process(diff, 0.56);
                    diff = self.rev_ap[3].process(diff, 0.52);
                    let rl = self.rev_buf_l[(self.rev_idx.wrapping_sub(2917)) & rev_mask];
                    let rr = self.rev_buf_r[(self.rev_idx.wrapping_sub(3541)) & rev_mask];
                    self.rev_lp_l = (1.0 - rev_lp_a) * rr + rev_lp_a * self.rev_lp_l;
                    self.rev_lp_r = (1.0 - rev_lp_a) * rl + rev_lp_a * self.rev_lp_r;
                    let fb = (0.30 + 0.56 * y).min(0.86);
                    self.rev_buf_l[self.rev_idx] = (diff + self.rev_lp_l * fb).tanh();
                    self.rev_buf_r[self.rev_idx] = (-diff + self.rev_lp_r * fb).tanh();
                    self.rev_idx = (self.rev_idx + 1) & rev_mask;

                    (ph_l + self.rev_lp_l * y * 0.72, ph_r + self.rev_lp_r * y * 0.72)
                }
                5 => {
                    // Program 5: Lo-Fi Vinyl + Chorus (X = vinyl age/warmth/LPF, Y = stereo analog chorus)
                    let age_fc = (12_000.0 * (950.0 / 12_000.0_f32).powf(x)).clamp(500.0, self.sr * 0.44);
                    let crack = if (self.rng.next_u32() & 0x3FF) == 0 {
                        self.rng.next_bipolar() * 0.08 * x
                    } else {
                        0.0
                    };
                    let vl = self.svf_l.process(dry_l + crack, age_fc, 0.9, SvfMode::Lp12, self.sr);
                    let vr = self.svf_r.process(dry_r - crack, age_fc, 0.9, SvfMode::Lp12, self.sr);

                    let d_l = ((9.0 + 7.5 * y * (0.5 + 0.5 * lfo_s)) * 0.001 * self.sr).clamp(16.0, (XY_MOD_LEN - 8) as f32);
                    let d_r = ((11.0 + 7.5 * y * (0.5 + 0.5 * lfo_c)) * 0.001 * self.sr).clamp(16.0, (XY_MOD_LEN - 8) as f32);
                    let cl = read_hermite_pow2(&self.mod_l, self.mod_idx, d_l, XY_MOD_MASK);
                    let cr = read_hermite_pow2(&self.mod_r, self.mod_idx, d_r, XY_MOD_MASK);
                    self.mod_l[self.mod_idx] = vl;
                    self.mod_r[self.mod_idx] = vr;
                    self.mod_idx = (self.mod_idx + 1) & XY_MOD_MASK;
                    (0.55 * vl + 0.65 * cl, 0.55 * vr + 0.65 * cr)
                }
                6 => {
                    // Program 6: RingMod + Echo (X = carrier 35..1800 Hz, Y = stereo echo)
                    let car_hz = 35.0 * (1800.0 / 35.0_f32).powf(x);
                    self.ring_phase += car_hz / self.sr;
                    if self.ring_phase >= 1.0 {
                        self.ring_phase -= 1.0;
                    }
                    let c_l = (self.ring_phase * TAU).sin();
                    let c_r = ((self.ring_phase + 0.18 * width) * TAU).sin();
                    let rl = dry_l * (0.35 + 0.65 * c_l);
                    let rr = dry_r * (0.35 + 0.65 * c_r);

                    let tap_l = read_hermite_pow2(&self.del_l, self.del_idx, del_l_samps, XY_DELAY_MASK);
                    let tap_r = read_hermite_pow2(&self.del_r, self.del_idx, del_r_samps, XY_DELAY_MASK);
                    let fb = (0.15 + 0.65 * y).min(0.82);
                    self.del_l[self.del_idx] = (rl + tap_r * fb).tanh();
                    self.del_r[self.del_idx] = (rr + tap_l * fb).tanh();
                    self.del_idx = (self.del_idx + 1) & XY_DELAY_MASK;
                    (rl + tap_l * y * 0.65, rr + tap_r * y * 0.65)
                }
                _ => {
                    // Program 7: Freeze Wash (X = spectral tone/diffusion, Y = infinite-style freeze tank)
                    let mono = 0.5 * (dry_l + dry_r);
                    let mut diff = self.rev_ap[0].process(mono, 0.70);
                    diff = self.rev_ap[1].process(diff, 0.68);
                    diff = self.rev_ap[2].process(diff, 0.64);
                    diff = self.rev_ap[3].process(diff, 0.60);

                    let rl = self.rev_buf_l[(self.rev_idx.wrapping_sub(3371)) & rev_mask];
                    let rr = self.rev_buf_r[(self.rev_idx.wrapping_sub(3917)) & rev_mask];
                    let tilt_fc = 600.0 * (10_000.0 / 600.0_f32).powf(x);
                    let tilt_a = lp_coeff_hz(tilt_fc, self.sr);
                    self.rev_lp_l = (1.0 - tilt_a) * rr + tilt_a * self.rev_lp_l;
                    self.rev_lp_r = (1.0 - tilt_a) * rl + tilt_a * self.rev_lp_r;

                    let fb = (0.55 + 0.40 * y).min(0.95);
                    let in_gate = 1.0 - 0.65 * y;
                    self.rev_buf_l[self.rev_idx] = (diff * in_gate + self.rev_lp_l * fb).tanh();
                    self.rev_buf_r[self.rev_idx] = (-diff * in_gate + self.rev_lp_r * fb).tanh();
                    self.rev_idx = (self.rev_idx + 1) & rev_mask;

                    (dry_l * 0.35 + self.rev_lp_l * 0.90, dry_r * 0.35 + self.rev_lp_r * 0.90)
                }
            };

            let sat_l = self.dc_l.process(self.sat_l.process(wet_l * drive) / drive.sqrt());
            let sat_r = self.dc_r.process(self.sat_r.process(wet_r * drive) / drive.sqrt());

            // Mid/Side stereo width adjustment
            let mid = 0.5 * (sat_l + sat_r);
            let side = 0.5 * (sat_l - sat_r) * (0.4 + 1.1 * width);
            let wide_l = mid + side;
            let wide_r = mid - side;

            let out_l = (dry_l * (1.0 - mix) + wide_l * mix) * master_gain;
            let out_r = (dry_r * (1.0 - mix) + wide_r * mix) * master_gain;

            l[i] = soft_limit(out_l);
            r[i] = soft_limit(out_r);
        }
    }
}

// ============================================================================
// Unit Tests — Contract, 52 Presets @ 48/96 kHz, Determinism & Zero Trademarks
// ============================================================================

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::{vec};
    use super::*;

    const FORBIDDEN_TRADEMARKS: &[&str] = &[
        "moog",
        "matriarch",
        "matratze",
        "korg",
        "kaoss",
        "swtd",
        "arturia",
        "roland",
        "r3w1nd",
        "sl1d3",
        "sync0p",
    ];

    fn assert_no_trademarks(field: &str, text: &str) {
        let lower = text.to_ascii_lowercase();
        for &tm in FORBIDDEN_TRADEMARKS {
            assert!(
                !lower.contains(tm),
                "Forbidden trademark '{}' found in {} = '{}'",
                tm,
                field,
                text
            );
        }
    }

    fn verify_instrument_contract<I: SympInstrument>(
        mut make: impl FnMut(f32) -> I,
        expected_id: &str,
        expected_name: &str,
        expected_cat: &str,
        expected_presets: usize,
        min_params: usize,
    ) {
        let mut inst = make(48_000.0);
        assert_eq!(inst.instrument_id(), expected_id);
        assert_eq!(inst.display_name(), expected_name);
        assert_eq!(inst.category(), expected_cat);
        assert_no_trademarks("instrument_id", inst.instrument_id());
        assert_no_trademarks("display_name", inst.display_name());
        assert_no_trademarks("category", inst.category());

        let specs = inst.param_specs();
        assert!(
            specs.len() >= min_params,
            "Expected >= {} params, got {}",
            min_params,
            specs.len()
        );
        for spec in specs {
            assert_no_trademarks("param.name", spec.name);
            assert_no_trademarks("param.group", spec.group);
            let mid = if spec.is_stepped {
                ((spec.min + spec.max) * 0.5).round()
            } else {
                (spec.min + spec.max) * 0.5
            };
            for &v in &[spec.min, mid, spec.max, spec.default] {
                inst.set_param(spec.id, v);
                let got = inst.get_param(spec.id);
                assert!(
                    (got - spec.clamp(v)).abs() < 1e-4,
                    "Param {} ({}) round-trip mismatch: set {}, got {}",
                    spec.id,
                    spec.name,
                    v,
                    got
                );
            }
        }

        assert_eq!(inst.preset_count(), expected_presets);

        for &sr in &[48_000.0_f32, 96_000.0_f32] {
            let mut eng = make(sr);
            let n = (sr * 0.35) as usize;
            let mut out_l = vec![0.0_f32; n];
            let mut out_r = vec![0.0_f32; n];
            let events = [
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 48, velocity: 0.92 } },
                SympEvent { sample_offset: (n / 8) as u32, kind: SympEventKind::NoteOn { note: 55, velocity: 0.88 } },
                SympEvent { sample_offset: (n / 4) as u32, kind: SympEventKind::NoteOn { note: 60, velocity: 0.90 } },
                SympEvent { sample_offset: (n / 2) as u32, kind: SympEventKind::NoteOn { note: 64, velocity: 0.86 } },
            ];

            for p_idx in 0..expected_presets {
                let meta = eng.preset_meta(p_idx);
                assert_no_trademarks("preset.name", meta.name);
                assert_no_trademarks("preset.category", meta.category);
                assert_no_trademarks("preset.author", meta.author);

                eng.reset();
                eng.load_preset(p_idx);
                out_l.fill(0.0);
                out_r.fill(0.0);
                eng.process(&events, &mut out_l, &mut out_r);

                let mut peak = 0.0_f32;
                let mut energy = 0.0_f32;
                for i in 0..n {
                    assert!(
                        out_l[i].is_finite() && out_r[i].is_finite(),
                        "Non-finite output in {} preset {} @ {} Hz",
                        expected_id,
                        meta.name,
                        sr
                    );
                    peak = peak.max(out_l[i].abs()).max(out_r[i].abs());
                    energy += out_l[i] * out_l[i] + out_r[i] * out_r[i];
                }
                assert!(
                    peak <= 1.0 + 1e-6,
                    "Peak {} > 1.0 in {} preset {} @ {} Hz",
                    peak,
                    expected_id,
                    meta.name,
                    sr
                );
                let rms = (energy / (2 * n) as f32).sqrt();
                assert!(
                    rms > 1e-3,
                    "Silent audio (rms={}) in {} preset {} @ {} Hz",
                    rms,
                    expected_id,
                    meta.name,
                    sr
                );
            }
        }

        // Bit-determinism across reset()
        let mut det = make(48_000.0);
        det.load_preset(0);
        let events = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 48, velocity: 0.92 } },
            SympEvent { sample_offset: 1024, kind: SympEventKind::NoteOn { note: 55, velocity: 0.85 } },
            SympEvent { sample_offset: 2048, kind: SympEventKind::NoteOn { note: 60, velocity: 0.88 } },
        ];
        let mut l1 = vec![0.0_f32; 4096];
        let mut r1 = vec![0.0_f32; 4096];
        let mut l2 = vec![0.0_f32; 4096];
        let mut r2 = vec![0.0_f32; 4096];

        det.reset();
        det.process(&events, &mut l1, &mut r1);
        det.reset();
        det.process(&events, &mut l2, &mut r2);

        for i in 0..4096 {
            assert_eq!(l1[i].to_bits(), l2[i].to_bits(), "Left channel non-deterministic at sample {}", i);
            assert_eq!(r1[i].to_bits(), r2[i].to_bits(), "Right channel non-deterministic at sample {}", i);
        }
    }

    fn verify_effect_contract<E: SympEffect>(
        mut make: impl FnMut(f32) -> E,
        expected_id: &str,
        expected_name: &str,
        expected_cat: &str,
        expected_presets: usize,
        min_params: usize,
    ) {
        let mut fx = make(48_000.0);
        assert_eq!(fx.effect_id(), expected_id);
        assert_eq!(fx.display_name(), expected_name);
        assert_eq!(fx.category(), expected_cat);
        assert_no_trademarks("effect_id", fx.effect_id());
        assert_no_trademarks("display_name", fx.display_name());
        assert_no_trademarks("category", fx.category());

        let specs = fx.param_specs();
        assert!(
            specs.len() >= min_params,
            "Expected >= {} params, got {}",
            min_params,
            specs.len()
        );
        for spec in specs {
            assert_no_trademarks("param.name", spec.name);
            assert_no_trademarks("param.group", spec.group);
            let mid = if spec.is_stepped {
                ((spec.min + spec.max) * 0.5).round()
            } else {
                (spec.min + spec.max) * 0.5
            };
            for &v in &[spec.min, mid, spec.max, spec.default] {
                fx.set_param(spec.id, v);
                let got = fx.get_param(spec.id);
                assert!(
                    (got - spec.clamp(v)).abs() < 1e-4,
                    "Param {} ({}) round-trip mismatch: set {}, got {}",
                    spec.id,
                    spec.name,
                    v,
                    got
                );
            }
        }

        assert_eq!(fx.preset_count(), expected_presets);

        for &sr in &[48_000.0_f32, 96_000.0_f32] {
            let mut eng = make(sr);
            let n = (sr * 0.35) as usize;
            let mut l = vec![0.0_f32; n];
            let mut r = vec![0.0_f32; n];

            for p_idx in 0..expected_presets {
                let meta = eng.preset_meta(p_idx);
                assert_no_trademarks("preset.name", meta.name);
                assert_no_trademarks("preset.category", meta.category);
                assert_no_trademarks("preset.author", meta.author);

                eng.reset();
                eng.load_preset(p_idx);
                for i in 0..n {
                    let t = i as f32 / sr;
                    let env = if t < 0.25 { (-t * 4.5).exp() } else { 0.0 };
                    l[i] = 0.45 * env * ((TAU * 220.0 * t).sin() + 0.5 * (TAU * 330.0 * t).sin());
                    r[i] = 0.45 * env * ((TAU * 220.5 * t).sin() + 0.5 * (TAU * 440.0 * t).sin());
                }
                eng.process_stereo(&mut l, &mut r);

                let mut peak = 0.0_f32;
                let mut energy = 0.0_f32;
                for i in 0..n {
                    assert!(
                        l[i].is_finite() && r[i].is_finite(),
                        "Non-finite output in {} preset {} @ {} Hz",
                        expected_id,
                        meta.name,
                        sr
                    );
                    peak = peak.max(l[i].abs()).max(r[i].abs());
                    energy += l[i] * l[i] + r[i] * r[i];
                }
                assert!(
                    peak <= 1.0 + 1e-6,
                    "Peak {} > 1.0 in {} preset {} @ {} Hz",
                    peak,
                    expected_id,
                    meta.name,
                    sr
                );
                let rms = (energy / (2 * n) as f32).sqrt();
                assert!(
                    rms > 1e-3,
                    "Silent audio (rms={}) in {} preset {} @ {} Hz",
                    rms,
                    expected_id,
                    meta.name,
                    sr
                );
            }
        }

        // Bit-determinism across reset()
        let mut det = make(48_000.0);
        det.load_preset(0);
        let n = 4096;
        let mut l1 = vec![0.0_f32; n];
        let mut r1 = vec![0.0_f32; n];
        let mut l2 = vec![0.0_f32; n];
        let mut r2 = vec![0.0_f32; n];
        for i in 0..n {
            let t = i as f32 / 48_000.0;
            let s = 0.5 * (TAU * 180.0 * t).sin();
            l1[i] = s;
            r1[i] = s * 0.9;
            l2[i] = s;
            r2[i] = s * 0.9;
        }
        det.reset();
        det.process_stereo(&mut l1, &mut r1);
        det.reset();
        det.process_stereo(&mut l2, &mut r2);
        for i in 0..n {
            assert_eq!(l1[i].to_bits(), l2[i].to_bits(), "Left channel non-deterministic at sample {}", i);
            assert_eq!(r1[i].to_bits(), r2[i].to_bits(), "Right channel non-deterministic at sample {}", i);
        }
    }

    #[test]
    fn test_paraphonic4_full_contract() {
        verify_instrument_contract(
            SympParaphonic4Engine::new,
            "org.symp.paraphonic4",
            "SYMP Quadra-4",
            "Analog Poly",
            12,
            16,
        );
    }

    #[test]
    fn test_hydrate_full_contract() {
        verify_instrument_contract(
            SympHydrateEngine::new,
            "org.symp.hydrate",
            "SYMP Droplet",
            "Texture",
            10,
            14,
        );
    }

    #[test]
    fn test_syncop_full_contract() {
        verify_instrument_contract(
            SympSyncopEngine::new,
            "org.symp.syncop",
            "SYMP Euclid",
            "Generative",
            10,
            14,
        );
    }

    #[test]
    fn test_rewind_full_contract() {
        verify_effect_contract(
            SympRewind::new,
            "org.symp.fx.rewind",
            "SYMP TapeBrake",
            "Time FX",
            10,
            12,
        );
    }

    #[test]
    fn test_slidexy_full_contract() {
        verify_effect_contract(
            SympSlideXY::new,
            "org.symp.fx.slidexy",
            "SYMP TouchPad",
            "Multi-FX",
            10,
            12,
        );
    }

    #[test]
    fn test_total_52_presets_and_euclidean_distribution() {
        let total = SympParaphonic4Engine::new(48_000.0).preset_count()
            + SympHydrateEngine::new(48_000.0).preset_count()
            + SympSyncopEngine::new(48_000.0).preset_count()
            + SympRewind::new(48_000.0).preset_count()
            + SympSlideXY::new(48_000.0).preset_count();
        assert_eq!(total, 52);

        // Verify exact Euclidean hit counts (K hits in N steps)
        let mut hits = 0u32;
        for s in 0..16 {
            if euclidean_hit(s, 16, 7, 0) {
                hits += 1;
            }
        }
        assert_eq!(hits, 7);

        let mut tresillo = 0u32;
        for s in 0..8 {
            if euclidean_hit(s, 8, 3, 0) {
                tresillo += 1;
            }
        }
        assert_eq!(tresillo, 3);
    }
}
