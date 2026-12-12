//! SYMP Percussion Synthesizers & Boutique Studio FX Suite.
//!
//! Pure-Rust, zero-external-dependency, zero-allocation (in real-time paths),
//! zero-trademark implementations of [`symp_model::SympInstrument`] and
//! [`symp_model::SympEffect`]:
//!
//! 1. [`SympSteamPercEngine`] (`"org.symp.steam_perc"`) — Semi-modular analog percussion
//!    synthesizer with dual FM VCOs, per-VCO pitch envelopes, white noise, 24 dB resonant
//!    LP/HP ladder filter, analog overdrive, and a built-in 8-step pitch & velocity sequencer.
//! 2. [`SympChaosDrumsEngine`] (`"org.symp.chaos_drums"`) — 6-channel sweetspot analog/FM/chaos
//!    drum machine (Kick, Snare, Clap, HiHat, FM Perc, Chaos Noise Hit) with kit morphing,
//!    bit/tape crunch, and bus punch.
//! 3. [`SympTapeCat`] (`"org.symp.fx.tapecat"`) — Vintage 3-head magnetic tape echo with
//!    independent head switches, wow & flutter LFOs, `Adaa1Tanh` tape hysteresis saturation,
//!    HF rolloff, deterministic tape hiss, and self-oscillating feedback.
//! 4. [`SympPump`] (`"org.symp.fx.pump"`) — Tempo-synced rhythmic sidechain volume & filter
//!    shaper with 6 selectable curve shapes, attack/release smoothing, filter-duck coupling,
//!    and full-band / bass-only multiband crossover mode.
//! 5. [`SympTimeZone`] (`"org.symp.fx.timezone"`) — Boutique time-warp micro-granular space
//!    and 8-channel modulated Hadamard diffusion tank reverb with freeze mode and stereo warp.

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

/// 4-pole nonlinear TPT ladder filter supporting LP24 and HP24 modes.
#[derive(Debug, Clone, Copy)]
struct LadderFilter24 {
    s: [f32; 4],
}

impl LadderFilter24 {
    const fn new() -> Self {
        Self { s: [0.0; 4] }
    }

    fn clear(&mut self) {
        self.s = [0.0; 4];
    }

    #[inline]
    fn process(&mut self, x: f32, cutoff_hz: f32, res: f32, high_pass: bool, sr: f32) -> f32 {
        let fc = cutoff_hz.clamp(25.0, sr * 0.42);
        let g = (PI * fc / sr).tan().clamp(1e-4, 4.0);
        let g1 = g / (1.0 + g);
        let g2 = g1 * g1;
        let g3 = g2 * g1;
        let g4 = g2 * g2;

        // Predict zero-delay feedback sum
        let k = res.clamp(0.0, 0.96) * 3.85;
        let s_sum = g3 * self.s[0] + g2 * self.s[1] + g1 * self.s[2] + self.s[3];
        let u = ((x - k * s_sum) / (1.0 + k * g4)).tanh();

        let mut v = u;
        let mut y = [0.0_f32; 4];
        for i in 0..4 {
            let delta = (v - self.s[i]) * g1;
            let out = delta + self.s[i];
            self.s[i] = (out + delta).tanh();
            y[i] = out;
            v = out;
        }

        if high_pass {
            // 4-pole high-pass pole-mixing combination: u - 4*y0 + 6*y1 - 4*y2 + y3
            (u - 4.0 * y[0] + 6.0 * y[1] - 4.0 * y[2] + y[3]).clamp(-4.0, 4.0)
        } else {
            y[3]
        }
    }
}

// ============================================================================
// 1. SYMP SteamPerc — Semi-Modular Analog Percussion Synthesizer
// ============================================================================

pub const STEAM_PERC_PARAM_COUNT: usize = 20;
pub const STEAM_PERC_PRESET_COUNT: usize = 12;

pub mod steam_param {
    pub const VCO1_FREQ: u32 = 0;
    pub const VCO1_WAVE: u32 = 1;
    pub const VCO1_PITCH_EG: u32 = 2;
    pub const VCO2_FREQ: u32 = 3;
    pub const VCO2_WAVE: u32 = 4;
    pub const VCO2_PITCH_EG: u32 = 5;
    pub const VCO_PITCH_DECAY: u32 = 6;
    pub const FM_DEPTH: u32 = 7;
    pub const VCO_MIX: u32 = 8;
    pub const NOISE_LEVEL: u32 = 9;
    pub const FILTER_MODE: u32 = 10;
    pub const FILTER_CUTOFF: u32 = 11;
    pub const FILTER_RES: u32 = 12;
    pub const FILTER_EG_AMT: u32 = 13;
    pub const FILTER_DECAY: u32 = 14;
    pub const VCA_DECAY: u32 = 15;
    pub const DRIVE: u32 = 16;
    pub const SEQ_TEMPO: u32 = 17;
    pub const SEQ_MODE: u32 = 18;
    pub const MASTER_GAIN: u32 = 19;
}

pub const STEAM_PERC_PARAM_SPECS: [ParamSpec; STEAM_PERC_PARAM_COUNT] = [
    ParamSpec::new(steam_param::VCO1_FREQ, "VCO1 Freq", "VCO1", 24.0, 1600.0, 78.0, "Hz", false),
    ParamSpec::new(steam_param::VCO1_WAVE, "VCO1 Wave", "VCO1", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(steam_param::VCO1_PITCH_EG, "VCO1 Pitch EG", "VCO1", -36.0, 36.0, 20.0, "st", false),
    ParamSpec::new(steam_param::VCO2_FREQ, "VCO2 Freq", "VCO2", 24.0, 2400.0, 162.0, "Hz", false),
    ParamSpec::new(steam_param::VCO2_WAVE, "VCO2 Wave", "VCO2", 0.0, 1.0, 1.0, "", true),
    ParamSpec::new(steam_param::VCO2_PITCH_EG, "VCO2 Pitch EG", "VCO2", -36.0, 36.0, 12.0, "st", false),
    ParamSpec::new(steam_param::VCO_PITCH_DECAY, "Pitch Decay", "Env", 5.0, 1200.0, 62.0, "ms", false),
    ParamSpec::new(steam_param::FM_DEPTH, "FM Depth", "VCO2", 0.0, 1.0, 0.38, "", false),
    ParamSpec::new(steam_param::VCO_MIX, "VCO Mix", "Mixer", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(steam_param::NOISE_LEVEL, "Noise Level", "Mixer", 0.0, 1.0, 0.20, "", false),
    ParamSpec::new(steam_param::FILTER_MODE, "Filter Mode", "Filter", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(steam_param::FILTER_CUTOFF, "Filter Cutoff", "Filter", 40.0, 16000.0, 1650.0, "Hz", false),
    ParamSpec::new(steam_param::FILTER_RES, "Filter Res", "Filter", 0.0, 0.95, 0.45, "", false),
    ParamSpec::new(steam_param::FILTER_EG_AMT, "Filter EG Amt", "Filter", -1.0, 1.0, 0.68, "", false),
    ParamSpec::new(steam_param::FILTER_DECAY, "Filter Decay", "Filter", 8.0, 2000.0, 135.0, "ms", false),
    ParamSpec::new(steam_param::VCA_DECAY, "VCA Decay", "Amp", 15.0, 2500.0, 210.0, "ms", false),
    ParamSpec::new(steam_param::DRIVE, "Overdrive", "Amp", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(steam_param::SEQ_TEMPO, "Seq Tempo", "Seq", 40.0, 240.0, 130.0, "BPM", false),
    ParamSpec::new(steam_param::SEQ_MODE, "Seq Mode", "Seq", 0.0, 2.0, 0.0, "", true),
    ParamSpec::new(steam_param::MASTER_GAIN, "Master Gain", "Master", 0.0, 1.2, 0.85, "", false),
];

#[derive(Debug, Clone, Copy)]
struct SteamPercPreset {
    name: &'static str,
    category: &'static str,
    params: [f32; STEAM_PERC_PARAM_COUNT],
    step_pitch_st: [f32; 8],
    step_vel: [f32; 8],
}

const STEAM_PERC_PRESETS: [SteamPercPreset; STEAM_PERC_PRESET_COUNT] = [
    SteamPercPreset {
        name: "Industrial Techno Pulse",
        category: "Percussion",
        params: [68.0, 0.0, 22.0, 148.0, 1.0, 14.0, 55.0, 0.42, 0.45, 0.18, 0.0, 1400.0, 0.48, 0.72, 130.0, 200.0, 0.55, 134.0, 0.0, 0.86],
        step_pitch_st: [0.0, 0.0, 7.0, 0.0, -2.0, 5.0, 0.0, 10.0],
        step_vel: [1.0, 0.62, 0.85, 0.55, 0.95, 0.70, 0.60, 0.88],
    },
    SteamPercPreset {
        name: "Analog Acid Perc",
        category: "Percussion",
        params: [92.0, 1.0, 12.0, 184.0, 0.0, 7.0, 48.0, 0.25, 0.40, 0.08, 0.0, 620.0, 0.82, 0.85, 165.0, 230.0, 0.62, 128.0, 0.0, 0.85],
        step_pitch_st: [0.0, 12.0, 3.0, 7.0, 0.0, 10.0, 5.0, -5.0],
        step_vel: [1.0, 0.75, 0.90, 0.60, 1.0, 0.72, 0.85, 0.68],
    },
    SteamPercPreset {
        name: "Deep Tribal Tom",
        category: "Percussion",
        params: [98.0, 0.0, 16.0, 147.0, 0.0, 10.0, 95.0, 0.18, 0.35, 0.12, 0.0, 1100.0, 0.35, 0.55, 220.0, 320.0, 0.28, 122.0, 0.0, 0.88],
        step_pitch_st: [0.0, -3.0, 4.0, 0.0, -5.0, 2.0, 7.0, -2.0],
        step_vel: [1.0, 0.68, 0.82, 0.58, 0.92, 0.74, 0.86, 0.64],
    },
    SteamPercPreset {
        name: "Metallic FM Groove",
        category: "Percussion",
        params: [210.0, 0.0, 8.0, 615.0, 1.0, -14.0, 70.0, 0.86, 0.68, 0.14, 0.0, 2900.0, 0.52, 0.62, 145.0, 195.0, 0.45, 130.0, 0.0, 0.82],
        step_pitch_st: [0.0, 5.0, -4.0, 9.0, 2.0, -7.0, 12.0, 3.0],
        step_vel: [0.95, 0.70, 0.88, 0.62, 1.0, 0.76, 0.80, 0.65],
    },
    SteamPercPreset {
        name: "Crispy Noise Snare",
        category: "Percussion",
        params: [185.0, 0.0, 14.0, 310.0, 1.0, 9.0, 32.0, 0.32, 0.35, 0.78, 0.0, 3600.0, 0.28, 0.60, 125.0, 175.0, 0.40, 126.0, 0.0, 0.85],
        step_pitch_st: [0.0, 2.0, 0.0, -2.0, 0.0, 3.0, 1.0, -1.0],
        step_vel: [1.0, 0.50, 0.85, 0.55, 1.0, 0.60, 0.80, 0.65],
    },
    SteamPercPreset {
        name: "Modular Kick Loop",
        category: "Percussion",
        params: [48.0, 0.0, 28.0, 96.0, 0.0, 18.0, 42.0, 0.16, 0.22, 0.06, 0.0, 920.0, 0.32, 0.70, 110.0, 260.0, 0.50, 132.0, 1.0, 0.88],
        step_pitch_st: [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, -2.0, 3.0],
        step_vel: [1.0, 0.55, 0.70, 0.65, 1.0, 0.50, 0.75, 0.82],
    },
    SteamPercPreset {
        name: "Sub Boiler Thump",
        category: "Percussion",
        params: [42.0, 0.0, 30.0, 84.0, 0.0, 16.0, 58.0, 0.12, 0.18, 0.05, 0.0, 540.0, 0.24, 0.58, 95.0, 340.0, 0.60, 120.0, 0.0, 0.90],
        step_pitch_st: [0.0, -2.0, 0.0, 0.0, 3.0, 0.0, -3.0, 0.0],
        step_vel: [1.0, 0.72, 0.85, 0.60, 0.96, 0.68, 0.80, 0.70],
    },
    SteamPercPreset {
        name: "Resonant Laser Zap",
        category: "Percussion",
        params: [320.0, 0.0, 34.0, 640.0, 0.0, 28.0, 88.0, 0.55, 0.50, 0.04, 0.0, 1200.0, 0.88, 0.92, 120.0, 180.0, 0.30, 138.0, 0.0, 0.80],
        step_pitch_st: [0.0, 7.0, 12.0, 5.0, -5.0, 10.0, 3.0, 0.0],
        step_vel: [1.0, 0.80, 0.92, 0.70, 0.95, 0.78, 0.88, 0.72],
    },
    SteamPercPreset {
        name: "Steam Valve Clank",
        category: "Percussion",
        params: [145.0, 1.0, -18.0, 412.0, 1.0, 24.0, 45.0, 0.92, 0.58, 0.45, 1.0, 950.0, 0.64, 0.55, 110.0, 160.0, 0.68, 128.0, 0.0, 0.82],
        step_pitch_st: [0.0, 4.0, -3.0, 7.0, 1.0, -5.0, 9.0, 2.0],
        step_vel: [1.0, 0.65, 0.90, 0.58, 0.94, 0.72, 0.86, 0.62],
    },
    SteamPercPreset {
        name: "High Pass Rattler",
        category: "Percussion",
        params: [280.0, 1.0, 10.0, 890.0, 1.0, -12.0, 30.0, 0.72, 0.62, 0.62, 1.0, 1800.0, 0.50, 0.48, 85.0, 115.0, 0.35, 136.0, 0.0, 0.82],
        step_pitch_st: [0.0, 3.0, 6.0, 2.0, 8.0, 1.0, 5.0, -2.0],
        step_vel: [0.95, 0.62, 0.85, 0.55, 1.0, 0.68, 0.78, 0.60],
    },
    SteamPercPreset {
        name: "Overdriven Bass Sequence",
        category: "Bass",
        params: [58.0, 1.0, 8.0, 116.0, 1.0, 4.0, 38.0, 0.22, 0.48, 0.05, 0.0, 780.0, 0.62, 0.78, 190.0, 290.0, 0.78, 126.0, 1.0, 0.84],
        step_pitch_st: [0.0, 0.0, 3.0, 0.0, 7.0, 5.0, 3.0, -2.0],
        step_vel: [1.0, 0.78, 0.90, 0.68, 1.0, 0.80, 0.86, 0.72],
    },
    SteamPercPreset {
        name: "Hypnotic Polyrhythm",
        category: "Percussion",
        params: [118.0, 0.0, 19.0, 355.0, 0.0, -16.0, 75.0, 0.64, 0.52, 0.22, 0.0, 2100.0, 0.66, 0.65, 150.0, 210.0, 0.44, 130.0, 2.0, 0.84],
        step_pitch_st: [0.0, 7.0, 2.0, 10.0, -3.0, 5.0, 12.0, 4.0],
        step_vel: [1.0, 0.66, 0.88, 0.62, 0.92, 0.74, 0.84, 0.58],
    },
];

/// Semi-modular analog percussion synthesizer with dual FM VCOs, 24 dB resonant LP/HP ladder
/// filter, analog overdrive, and built-in 8-step pitch & velocity sequencer.
#[derive(Clone)]
pub struct SympSteamPercEngine {
    sr: f32,
    params: [f32; STEAM_PERC_PARAM_COUNT],
    step_pitch_st: [f32; 8],
    step_vel: [f32; 8],

    // Voice oscillators & envelopes
    vco1_phase: f32,
    vco2_phase: f32,
    pitch_env: f32,
    filter_env: f32,
    vca_env: f32,
    vca_attack_env: f32,
    voice_vel: f32,
    note_pitch_st: f32,
    current_step: usize,
    seq_phase_samples: f32,
    note_held: bool,

    // Filter, drive, subtle stereo micro-delay, DC blocker
    ladder: LadderFilter24,
    drive_sat: Adaa1Tanh,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    rng: DetRng,
    haas_buf: [f32; 64],
    haas_idx: usize,
    cutoff_smooth: Smoother,
    gain_smooth: Smoother,
}

impl SympSteamPercEngine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut eng = Self {
            sr,
            params: STEAM_PERC_PRESETS[0].params,
            step_pitch_st: STEAM_PERC_PRESETS[0].step_pitch_st,
            step_vel: STEAM_PERC_PRESETS[0].step_vel,
            vco1_phase: 0.0,
            vco2_phase: 0.0,
            pitch_env: 0.0,
            filter_env: 0.0,
            vca_env: 0.0,
            vca_attack_env: 0.0,
            voice_vel: 0.0,
            note_pitch_st: 0.0,
            current_step: 0,
            seq_phase_samples: 0.0,
            note_held: false,
            ladder: LadderFilter24::new(),
            drive_sat: Adaa1Tanh::new(),
            dc_l: SrDcBlocker::new(sr, 18.0),
            dc_r: SrDcBlocker::new(sr, 18.0),
            rng: DetRng::new(0x57EA_493C_0102_0304),
            haas_buf: [0.0; 64],
            haas_idx: 0,
            cutoff_smooth: Smoother::new(STEAM_PERC_PRESETS[0].params[steam_param::FILTER_CUTOFF as usize], 4.0, sr),
            gain_smooth: Smoother::new(STEAM_PERC_PRESETS[0].params[steam_param::MASTER_GAIN as usize], 5.0, sr),
        };
        eng.load_preset(0);
        eng
    }

    #[inline]
    fn trigger_step(&mut self, note_st: f32, velocity: f32) {
        let step_vel = self.step_vel[self.current_step];
        let step_st = self.step_pitch_st[self.current_step];
        self.note_pitch_st = note_st + step_st;
        self.voice_vel = (velocity.clamp(0.05, 1.0) * (0.45 + 0.55 * step_vel)).clamp(0.05, 1.0);
        self.pitch_env = 1.0;
        self.filter_env = 1.0;
        self.vca_env = 1.0;
        self.vca_attack_env = 0.0;
        // Phase reset for punchy, consistent percussion transients
        self.vco1_phase = 0.0;
        self.vco2_phase = 0.25;
        self.current_step = (self.current_step + 1) & 7;
    }

    #[inline]
    fn osc_sample(phase: f32, dt: f32, square: bool) -> f32 {
        if square {
            let mut y = if phase < 0.5 { 1.0 } else { -1.0 };
            y += poly_blep(phase, dt);
            let p2 = (phase + 0.5) - (phase + 0.5).floor();
            y -= poly_blep(p2, dt);
            y
        } else {
            // Triangle wave in [-1, 1]
            let p = phase;
            if p < 0.25 {
                4.0 * p
            } else if p < 0.75 {
                2.0 - 4.0 * p
            } else {
                4.0 * p - 4.0
            }
        }
    }
}

impl SympInstrument for SympSteamPercEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.steam_perc"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Piston"
    }

    fn category(&self) -> &'static str {
        "Percussion"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &STEAM_PERC_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        self.params.get(id as usize).copied().unwrap_or(0.0)
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < STEAM_PERC_PARAM_COUNT {
            let clamped = STEAM_PERC_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = clamped;
            if id == steam_param::FILTER_CUTOFF {
                self.cutoff_smooth.set_target(clamped);
            } else if id == steam_param::MASTER_GAIN {
                self.gain_smooth.set_target(clamped);
            }
        }
    }

    fn preset_count(&self) -> usize {
        STEAM_PERC_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(STEAM_PERC_PRESET_COUNT - 1);
        let p = &STEAM_PERC_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(STEAM_PERC_PRESET_COUNT - 1);
        let p = &STEAM_PERC_PRESETS[idx];
        self.params = p.params;
        self.step_pitch_st = p.step_pitch_st;
        self.step_vel = p.step_vel;
        self.cutoff_smooth.reset(self.params[steam_param::FILTER_CUTOFF as usize]);
        self.gain_smooth.reset(self.params[steam_param::MASTER_GAIN as usize]);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.dc_l.set_sample_rate(self.sr, 18.0);
        self.dc_r.set_sample_rate(self.sr, 18.0);
        self.cutoff_smooth.set_time_ms(4.0, self.sr);
        self.gain_smooth.set_time_ms(5.0, self.sr);
    }

    fn reset(&mut self) {
        self.vco1_phase = 0.0;
        self.vco2_phase = 0.0;
        self.pitch_env = 0.0;
        self.filter_env = 0.0;
        self.vca_env = 0.0;
        self.vca_attack_env = 0.0;
        self.voice_vel = 0.0;
        self.note_pitch_st = 0.0;
        self.current_step = 0;
        self.seq_phase_samples = 0.0;
        self.note_held = false;
        self.ladder.clear();
        self.drive_sat.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.rng = DetRng::new(0x57EA_493C_0102_0304);
        self.haas_buf.fill(0.0);
        self.haas_idx = 0;
        self.cutoff_smooth.reset(self.params[steam_param::FILTER_CUTOFF as usize]);
        self.gain_smooth.reset(self.params[steam_param::MASTER_GAIN as usize]);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        let mut ev_idx = 0;

        let vco1_base = self.params[steam_param::VCO1_FREQ as usize];
        let vco1_sq = self.params[steam_param::VCO1_WAVE as usize] >= 0.5;
        let vco1_eg = self.params[steam_param::VCO1_PITCH_EG as usize];
        let vco2_base = self.params[steam_param::VCO2_FREQ as usize];
        let vco2_sq = self.params[steam_param::VCO2_WAVE as usize] >= 0.5;
        let vco2_eg = self.params[steam_param::VCO2_PITCH_EG as usize];
        let pitch_dec = one_pole_coeff(self.params[steam_param::VCO_PITCH_DECAY as usize], self.sr);
        let fm_depth = self.params[steam_param::FM_DEPTH as usize];
        let vco_mix = self.params[steam_param::VCO_MIX as usize];
        let noise_lvl = self.params[steam_param::NOISE_LEVEL as usize];
        let hp_mode = self.params[steam_param::FILTER_MODE as usize] >= 0.5;
        let res = self.params[steam_param::FILTER_RES as usize];
        let f_eg_amt = self.params[steam_param::FILTER_EG_AMT as usize];
        let f_dec = one_pole_coeff(self.params[steam_param::FILTER_DECAY as usize], self.sr);
        let vca_dec = one_pole_coeff(self.params[steam_param::VCA_DECAY as usize], self.sr);
        let vca_att = 1.0 - one_pole_coeff(1.2, self.sr);
        let drive = 1.0 + self.params[steam_param::DRIVE as usize] * 5.5;
        let tempo = self.params[steam_param::SEQ_TEMPO as usize];
        let seq_mode = self.params[steam_param::SEQ_MODE as usize].round() as u32;
        let step_samples = (self.sr * 15.0 / tempo.max(30.0)).max(64.0);
        let haas_delay = ((0.00045 * self.sr) as usize).clamp(4, 58);

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                match events[ev_idx].kind {
                    SympEventKind::NoteOn { note, velocity } => {
                        let rel_st = (note as f32 - 48.0).clamp(-24.0, 36.0);
                        self.note_held = true;
                        self.seq_phase_samples = 0.0;
                        self.trigger_step(rel_st, velocity);
                    }
                    SympEventKind::NoteOff { .. } => {
                        self.note_held = false;
                    }
                    _ => {}
                }
                ev_idx += 1;
            }

            // Internal 8-step sequencer clock (active in FreeRun mode, or while note held in StepAdv)
            if seq_mode == 1 || (seq_mode == 2 && self.note_held) {
                self.seq_phase_samples += 1.0;
                if self.seq_phase_samples >= step_samples {
                    self.seq_phase_samples -= step_samples;
                    self.trigger_step(0.0, 0.88);
                }
            }

            // Envelopes
            self.pitch_env *= pitch_dec;
            self.filter_env *= f_dec;
            self.vca_env *= vca_dec;
            self.vca_attack_env += vca_att * (1.0 - self.vca_attack_env);

            let amp = self.vca_env * self.vca_attack_env * self.voice_vel;
            let cutoff_base = self.cutoff_smooth.next();
            let master = self.gain_smooth.next();

            if amp < 1e-6 && self.vca_env < 1e-6 {
                out_l[i] = 0.0;
                out_r[i] = 0.0;
                continue;
            }

            // Dual VCOs with per-VCO pitch envelope and 1 -> 2 FM
            let f1 = (vco1_base * 2.0_f32.powf((self.note_pitch_st + vco1_eg * self.pitch_env) / 12.0))
                .clamp(16.0, self.sr * 0.44);
            let dt1 = (f1 / self.sr).clamp(1e-6, 0.45);
            let v1 = Self::osc_sample(self.vco1_phase, dt1, vco1_sq);
            self.vco1_phase += dt1;
            if self.vco1_phase >= 1.0 {
                self.vco1_phase -= 1.0;
            }

            let f2_base = vco2_base * 2.0_f32.powf((self.note_pitch_st + vco2_eg * self.pitch_env) / 12.0);
            let fm_hz = v1 * fm_depth * fm_depth * f2_base * 3.2;
            let f2 = (f2_base + fm_hz).clamp(16.0, self.sr * 0.44);
            let dt2 = (f2 / self.sr).clamp(1e-6, 0.45);
            let v2 = Self::osc_sample(self.vco2_phase, dt2, vco2_sq);
            self.vco2_phase += dt2;
            if self.vco2_phase >= 1.0 {
                self.vco2_phase -= 1.0;
            }

            let noise = self.rng.next_bipolar() * noise_lvl;
            let mix = v1 * (1.0 - vco_mix) + v2 * vco_mix + noise;

            // 24 dB resonant LP/HP ladder filter
            let env_oct = f_eg_amt * self.filter_env * 4.5;
            let fc = (cutoff_base * 2.0_f32.powf(env_oct)).clamp(30.0, self.sr * 0.42);
            let filt = self.ladder.process(mix * 0.85, fc, res, hp_mode, self.sr);

            // Analog overdrive + VCA
            let driven = self.drive_sat.process(filt * drive) * amp * master * 1.15;

            // Subtle stereo width via micro-Haas + alternating step pan
            self.haas_buf[self.haas_idx] = driven;
            let delayed = self.haas_buf[self.haas_idx.wrapping_sub(haas_delay) & 63];
            self.haas_idx = (self.haas_idx + 1) & 63;

            let pan = if (self.current_step & 1) == 0 { 0.46 } else { 0.54 };
            let raw_l = self.dc_l.process(driven * (1.0 - pan) * 1.6 + delayed * 0.22);
            let raw_r = self.dc_r.process(driven * pan * 1.6 - delayed * 0.14 + driven * 0.12);

            out_l[i] = soft_limit(raw_l);
            out_r[i] = soft_limit(raw_r);
        }
    }
}

// ============================================================================
// 2. SYMP ChaosDrums — 6-Channel Sweetspot Analog / FM / Chaos Drum Machine
// ============================================================================

pub const CHAOS_DRUMS_PARAM_COUNT: usize = 16;
pub const CHAOS_DRUMS_PRESET_COUNT: usize = 10;

pub mod chaos_param {
    pub const KIT_MORPH: u32 = 0;
    pub const KICK_TUNE: u32 = 1;
    pub const KICK_DECAY: u32 = 2;
    pub const SNARE_TONE: u32 = 3;
    pub const SNARE_SNAP: u32 = 4;
    pub const CLAP_SPREAD: u32 = 5;
    pub const HAT_DECAY: u32 = 6;
    pub const HAT_METAL: u32 = 7;
    pub const FM_RATIO: u32 = 8;
    pub const FM_INDEX: u32 = 9;
    pub const CHAOS_AMT: u32 = 10;
    pub const BIT_CRUNCH: u32 = 11;
    pub const TAPE_CRUNCH: u32 = 12;
    pub const BUS_PUNCH: u32 = 13;
    pub const STEREO_WIDTH: u32 = 14;
    pub const MASTER_GAIN: u32 = 15;
}

pub const CHAOS_DRUMS_PARAM_SPECS: [ParamSpec; CHAOS_DRUMS_PARAM_COUNT] = [
    ParamSpec::new(chaos_param::KIT_MORPH, "Kit Morph", "Macro", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(chaos_param::KICK_TUNE, "Kick Tune", "Kick", 30.0, 110.0, 52.0, "Hz", false),
    ParamSpec::new(chaos_param::KICK_DECAY, "Kick Decay", "Kick", 40.0, 900.0, 240.0, "ms", false),
    ParamSpec::new(chaos_param::SNARE_TONE, "Snare Tone", "Snare", 120.0, 420.0, 205.0, "Hz", false),
    ParamSpec::new(chaos_param::SNARE_SNAP, "Snare Snap", "Snare", 0.0, 1.0, 0.62, "", false),
    ParamSpec::new(chaos_param::CLAP_SPREAD, "Clap Spread", "Clap", 0.0, 1.0, 0.50, "", false),
    ParamSpec::new(chaos_param::HAT_DECAY, "Hat Decay", "HiHat", 15.0, 650.0, 95.0, "ms", false),
    ParamSpec::new(chaos_param::HAT_METAL, "Hat Metal", "HiHat", 0.0, 1.0, 0.55, "", false),
    ParamSpec::new(chaos_param::FM_RATIO, "FM Ratio", "FM", 0.5, 8.0, 2.35, "", false),
    ParamSpec::new(chaos_param::FM_INDEX, "FM Index", "FM", 0.0, 1.0, 0.55, "", false),
    ParamSpec::new(chaos_param::CHAOS_AMT, "Chaos Amount", "Chaos", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(chaos_param::BIT_CRUNCH, "Bit Crunch", "Bus", 0.0, 1.0, 0.15, "", false),
    ParamSpec::new(chaos_param::TAPE_CRUNCH, "Tape Crunch", "Bus", 0.0, 1.0, 0.32, "", false),
    ParamSpec::new(chaos_param::BUS_PUNCH, "Bus Punch", "Bus", 0.0, 1.0, 0.50, "", false),
    ParamSpec::new(chaos_param::STEREO_WIDTH, "Stereo Width", "Master", 0.0, 1.0, 0.72, "", false),
    ParamSpec::new(chaos_param::MASTER_GAIN, "Master Gain", "Master", 0.0, 1.2, 0.86, "", false),
];

#[derive(Debug, Clone, Copy)]
struct ChaosKitPreset {
    name: &'static str,
    category: &'static str,
    params: [f32; CHAOS_DRUMS_PARAM_COUNT],
}

const CHAOS_DRUMS_PRESETS: [ChaosKitPreset; CHAOS_DRUMS_PRESET_COUNT] = [
    ChaosKitPreset {
        name: "Warehouse Analog Kit",
        category: "Drums",
        params: [0.35, 50.0, 260.0, 198.0, 0.68, 0.52, 92.0, 0.54, 2.20, 0.52, 0.42, 0.12, 0.38, 0.58, 0.72, 0.86],
    },
    ChaosKitPreset {
        name: "Broken Tape Machine",
        category: "Drums",
        params: [0.64, 46.0, 310.0, 175.0, 0.55, 0.68, 120.0, 0.62, 1.85, 0.64, 0.60, 0.34, 0.78, 0.62, 0.65, 0.84],
    },
    ChaosKitPreset {
        name: "FM Industrial Foundry",
        category: "Drums",
        params: [0.78, 56.0, 195.0, 265.0, 0.80, 0.45, 78.0, 0.88, 3.73, 0.90, 0.82, 0.28, 0.62, 0.70, 0.80, 0.84],
    },
    ChaosKitPreset {
        name: "Crisp Electro Punch",
        category: "Drums",
        params: [0.22, 54.0, 210.0, 225.0, 0.84, 0.42, 65.0, 0.48, 2.00, 0.45, 0.30, 0.08, 0.22, 0.76, 0.78, 0.88],
    },
    ChaosKitPreset {
        name: "Lo-Fi Bitcrushed Kit",
        category: "Drums",
        params: [0.58, 48.0, 230.0, 190.0, 0.64, 0.60, 88.0, 0.70, 2.85, 0.58, 0.65, 0.74, 0.52, 0.55, 0.60, 0.84],
    },
    ChaosKitPreset {
        name: "Deep Dub Techno Kit",
        category: "Drums",
        params: [0.40, 40.0, 420.0, 165.0, 0.46, 0.78, 140.0, 0.42, 1.50, 0.40, 0.38, 0.14, 0.56, 0.48, 0.85, 0.88],
    },
    ChaosKitPreset {
        name: "Glitch Chaos Percussion",
        category: "Drums",
        params: [0.92, 62.0, 155.0, 310.0, 0.76, 0.85, 110.0, 0.92, 5.42, 0.95, 0.96, 0.48, 0.44, 0.64, 0.90, 0.82],
    },
    ChaosKitPreset {
        name: "Tight Acid House Kit",
        category: "Drums",
        params: [0.28, 52.0, 225.0, 215.0, 0.74, 0.48, 72.0, 0.52, 2.50, 0.48, 0.25, 0.06, 0.30, 0.68, 0.70, 0.86],
    },
    ChaosKitPreset {
        name: "Dark Ritual Drums",
        category: "Drums",
        params: [0.52, 38.0, 520.0, 148.0, 0.50, 0.74, 210.0, 0.66, 1.41, 0.68, 0.54, 0.18, 0.66, 0.56, 0.82, 0.86],
    },
    ChaosKitPreset {
        name: "Hyper Metallic Kit",
        category: "Drums",
        params: [0.84, 68.0, 175.0, 340.0, 0.82, 0.38, 160.0, 0.96, 4.62, 0.88, 0.78, 0.22, 0.36, 0.72, 0.88, 0.84],
    },
];

/// 6-channel sweetspot analog/FM/chaos drum machine:
/// Ch0 Kick, Ch1 Snare, Ch2 Clap, Ch3 HiHat, Ch4 FM Perc, Ch5 Chaos Noise Hit.
#[derive(Clone)]
pub struct SympChaosDrumsEngine {
    sr: f32,
    params: [f32; CHAOS_DRUMS_PARAM_COUNT],
    rng: DetRng,

    // Ch0: Kick
    kick_phase: f32,
    kick_amp: f32,
    kick_pitch_env: f32,
    kick_click_env: f32,
    kick_vel: f32,
    kick_pitch_mult: f32,

    // Ch1: Snare
    snare_p1: f32,
    snare_p2: f32,
    snare_body_env: f32,
    snare_noise_env: f32,
    snare_vel: f32,
    snare_svf: CytomicSvf,

    // Ch2: Clap
    clap_age_samps: f32,
    clap_tail_env: f32,
    clap_active: bool,
    clap_vel: f32,
    clap_svf: CytomicSvf,

    // Ch3: HiHat (6-osc metallic cluster)
    hat_phases: [f32; 6],
    hat_env: f32,
    hat_open: bool,
    hat_vel: f32,
    hat_svf: CytomicSvf,

    // Ch4: FM Perc
    fm_car_phase: f32,
    fm_mod_phase: f32,
    fm_amp_env: f32,
    fm_mod_env: f32,
    fm_base_hz: f32,
    fm_vel: f32,

    // Ch5: Chaos Noise Hit
    chaos_x: f32,
    chaos_y: f32,
    chaos_env: f32,
    chaos_vel: f32,
    chaos_svf: CytomicSvf,

    // Bus FX: Bit/SR crunch, tape saturation, punch compressor, DC blocker
    crush_counter: f32,
    crush_hold_l: f32,
    crush_hold_r: f32,
    tape_sat_l: Adaa1Tanh,
    tape_sat_r: Adaa1Tanh,
    tape_lp_l: f32,
    tape_lp_r: f32,
    bus_env: f32,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    gain_smooth: Smoother,
}

impl SympChaosDrumsEngine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut eng = Self {
            sr,
            params: CHAOS_DRUMS_PRESETS[0].params,
            rng: DetRng::new(0xC4A0_5D80_9911_2233),
            kick_phase: 0.0,
            kick_amp: 0.0,
            kick_pitch_env: 0.0,
            kick_click_env: 0.0,
            kick_vel: 0.0,
            kick_pitch_mult: 1.0,
            snare_p1: 0.0,
            snare_p2: 0.0,
            snare_body_env: 0.0,
            snare_noise_env: 0.0,
            snare_vel: 0.0,
            snare_svf: CytomicSvf::new(),
            clap_age_samps: 0.0,
            clap_tail_env: 0.0,
            clap_active: false,
            clap_vel: 0.0,
            clap_svf: CytomicSvf::new(),
            hat_phases: [0.0; 6],
            hat_env: 0.0,
            hat_open: false,
            hat_vel: 0.0,
            hat_svf: CytomicSvf::new(),
            fm_car_phase: 0.0,
            fm_mod_phase: 0.0,
            fm_amp_env: 0.0,
            fm_mod_env: 0.0,
            fm_base_hz: 180.0,
            fm_vel: 0.0,
            chaos_x: 0.37,
            chaos_y: -0.41,
            chaos_env: 0.0,
            chaos_vel: 0.0,
            chaos_svf: CytomicSvf::new(),
            crush_counter: 0.0,
            crush_hold_l: 0.0,
            crush_hold_r: 0.0,
            tape_sat_l: Adaa1Tanh::new(),
            tape_sat_r: Adaa1Tanh::new(),
            tape_lp_l: 0.0,
            tape_lp_r: 0.0,
            bus_env: 0.0,
            dc_l: SrDcBlocker::new(sr, 18.0),
            dc_r: SrDcBlocker::new(sr, 18.0),
            gain_smooth: Smoother::new(CHAOS_DRUMS_PRESETS[0].params[chaos_param::MASTER_GAIN as usize], 5.0, sr),
        };
        eng.load_preset(0);
        eng
    }

    #[inline]
    fn trigger_note(&mut self, note: u8, velocity: f32) {
        let vel = velocity.clamp(0.05, 1.0);
        match note {
            35 | 36 => {
                self.kick_phase = 0.0;
                self.kick_amp = 1.0;
                self.kick_pitch_env = 1.0;
                self.kick_click_env = 1.0;
                self.kick_vel = vel;
                self.kick_pitch_mult = if note == 35 { 0.90 } else { 1.0 };
            }
            38 | 40 => {
                self.snare_p1 = 0.0;
                self.snare_p2 = 0.0;
                self.snare_body_env = 1.0;
                self.snare_noise_env = 1.0;
                self.snare_vel = vel;
            }
            37 | 39 => {
                self.clap_age_samps = 0.0;
                self.clap_tail_env = 1.0;
                self.clap_active = true;
                self.clap_vel = vel;
            }
            42 | 44 | 46 => {
                self.hat_env = 1.0;
                self.hat_open = note == 46;
                self.hat_vel = vel;
            }
            41 | 43 | 45 | 47 | 48 | 50 => {
                self.fm_car_phase = 0.0;
                self.fm_mod_phase = 0.0;
                self.fm_amp_env = 1.0;
                self.fm_mod_env = 1.0;
                self.fm_base_hz = midi_note_to_hz(note as f32 + 12.0).clamp(80.0, 900.0);
                self.fm_vel = vel;
            }
            49 | 51 => {
                self.chaos_x = 0.31 + 0.4 * vel;
                self.chaos_y = -0.27;
                self.chaos_env = 1.0;
                self.chaos_vel = vel;
            }
            other => {
                // Route any arbitrary MIDI note cleanly across the 6 drum channels
                match (other as usize) % 6 {
                    0 => self.trigger_note(36, vel),
                    1 => self.trigger_note(38, vel),
                    2 => self.trigger_note(39, vel),
                    3 => self.trigger_note(42, vel),
                    4 => {
                        self.fm_car_phase = 0.0;
                        self.fm_mod_phase = 0.0;
                        self.fm_amp_env = 1.0;
                        self.fm_mod_env = 1.0;
                        self.fm_base_hz = midi_note_to_hz(other as f32).clamp(75.0, 1200.0);
                        self.fm_vel = vel;
                    }
                    _ => self.trigger_note(49, vel),
                }
            }
        }
    }
}

impl SympInstrument for SympChaosDrumsEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.chaos_drums"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Fractura"
    }

    fn category(&self) -> &'static str {
        "Drums"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &CHAOS_DRUMS_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        self.params.get(id as usize).copied().unwrap_or(0.0)
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < CHAOS_DRUMS_PARAM_COUNT {
            let clamped = CHAOS_DRUMS_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = clamped;
            if id == chaos_param::MASTER_GAIN {
                self.gain_smooth.set_target(clamped);
            }
        }
    }

    fn preset_count(&self) -> usize {
        CHAOS_DRUMS_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(CHAOS_DRUMS_PRESET_COUNT - 1);
        let p = &CHAOS_DRUMS_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(CHAOS_DRUMS_PRESET_COUNT - 1);
        self.params = CHAOS_DRUMS_PRESETS[idx].params;
        self.gain_smooth.reset(self.params[chaos_param::MASTER_GAIN as usize]);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.dc_l.set_sample_rate(self.sr, 18.0);
        self.dc_r.set_sample_rate(self.sr, 18.0);
        self.gain_smooth.set_time_ms(5.0, self.sr);
    }

    fn reset(&mut self) {
        self.rng = DetRng::new(0xC4A0_5D80_9911_2233);
        self.kick_phase = 0.0;
        self.kick_amp = 0.0;
        self.kick_pitch_env = 0.0;
        self.kick_click_env = 0.0;
        self.kick_vel = 0.0;
        self.kick_pitch_mult = 1.0;
        self.snare_p1 = 0.0;
        self.snare_p2 = 0.0;
        self.snare_body_env = 0.0;
        self.snare_noise_env = 0.0;
        self.snare_vel = 0.0;
        self.snare_svf.clear();
        self.clap_age_samps = 0.0;
        self.clap_tail_env = 0.0;
        self.clap_active = false;
        self.clap_vel = 0.0;
        self.clap_svf.clear();
        self.hat_phases = [0.0; 6];
        self.hat_env = 0.0;
        self.hat_open = false;
        self.hat_vel = 0.0;
        self.hat_svf.clear();
        self.fm_car_phase = 0.0;
        self.fm_mod_phase = 0.0;
        self.fm_amp_env = 0.0;
        self.fm_mod_env = 0.0;
        self.fm_base_hz = 180.0;
        self.fm_vel = 0.0;
        self.chaos_x = 0.37;
        self.chaos_y = -0.41;
        self.chaos_env = 0.0;
        self.chaos_vel = 0.0;
        self.chaos_svf.clear();
        self.crush_counter = 0.0;
        self.crush_hold_l = 0.0;
        self.crush_hold_r = 0.0;
        self.tape_sat_l.clear();
        self.tape_sat_r.clear();
        self.tape_lp_l = 0.0;
        self.tape_lp_r = 0.0;
        self.bus_env = 0.0;
        self.dc_l.clear();
        self.dc_r.clear();
        self.gain_smooth.reset(self.params[chaos_param::MASTER_GAIN as usize]);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        const HAT_RATIOS: [f32; 6] = [1.0, 1.342, 1.617, 1.926, 2.502, 2.663];
        let frames = out_l.len().min(out_r.len());
        let mut ev_idx = 0;

        let morph = self.params[chaos_param::KIT_MORPH as usize];
        let kick_tune = self.params[chaos_param::KICK_TUNE as usize] * (0.90 + 0.22 * morph);
        let kick_dec = one_pole_coeff(self.params[chaos_param::KICK_DECAY as usize], self.sr);
        let kick_pdec = one_pole_coeff(24.0 + 18.0 * morph, self.sr);
        let kick_cdec = one_pole_coeff(3.5, self.sr);

        let snare_tone = self.params[chaos_param::SNARE_TONE as usize] * (0.88 + 0.25 * morph);
        let snare_snap = self.params[chaos_param::SNARE_SNAP as usize];
        let snare_bdec = one_pole_coeff(68.0, self.sr);
        let snare_ndec = one_pole_coeff(105.0 + 90.0 * snare_snap, self.sr);

        let clap_spread = self.params[chaos_param::CLAP_SPREAD as usize];
        let clap_tdec = one_pole_coeff(125.0 + 115.0 * clap_spread, self.sr);
        let clap_burst_ms = 8.0 + 9.0 * clap_spread;

        let hat_dec_ms = self.params[chaos_param::HAT_DECAY as usize];
        let hat_dec_closed = one_pole_coeff(hat_dec_ms, self.sr);
        let hat_dec_open = one_pole_coeff((hat_dec_ms * 3.4).min(900.0), self.sr);
        let hat_metal = self.params[chaos_param::HAT_METAL as usize];

        let fm_ratio = self.params[chaos_param::FM_RATIO as usize] * (0.85 + 0.35 * morph);
        let fm_index = (self.params[chaos_param::FM_INDEX as usize] + 0.25 * morph).min(1.2) * 7.0;
        let fm_adec = one_pole_coeff(185.0, self.sr);
        let fm_mdec = one_pole_coeff(62.0, self.sr);

        let chaos_amt = (self.params[chaos_param::CHAOS_AMT as usize] + 0.2 * morph).min(1.0);
        let chaos_dec = one_pole_coeff(165.0 + 140.0 * chaos_amt, self.sr);

        let bit_crunch = self.params[chaos_param::BIT_CRUNCH as usize];
        let sr_div = 1.0 + bit_crunch * bit_crunch * 14.0;
        let bit_steps = (256.0 * (1.0 - 0.92 * bit_crunch)).max(8.0);

        let tape_crunch = self.params[chaos_param::TAPE_CRUNCH as usize];
        let tape_drive = 1.0 + tape_crunch * 4.5;
        let tape_lp_a = lp_coeff_hz(14_000.0 - 9_500.0 * tape_crunch, self.sr);

        let bus_punch = self.params[chaos_param::BUS_PUNCH as usize];
        let comp_att = 1.0 - one_pole_coeff(2.5, self.sr);
        let comp_rel = 1.0 - one_pole_coeff(68.0, self.sr);
        let width = self.params[chaos_param::STEREO_WIDTH as usize];

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                if let SympEventKind::NoteOn { note, velocity } = events[ev_idx].kind {
                    self.trigger_note(note, velocity);
                }
                ev_idx += 1;
            }

            let noise = self.rng.next_bipolar();

            // Ch0: Analog Kick (Center)
            let mut kick_out = 0.0;
            if self.kick_amp > 1e-5 {
                let f_kick = (kick_tune * self.kick_pitch_mult) * (1.0 + 3.8 * self.kick_pitch_env);
                self.kick_phase += (f_kick / self.sr).clamp(0.0, 0.45);
                if self.kick_phase >= 1.0 {
                    self.kick_phase -= 1.0;
                }
                let body = (self.kick_phase * TAU).sin();
                let click = (noise * 0.4 + 0.6) * self.kick_click_env * 0.55;
                kick_out = ((body * (1.2 + 0.8 * morph)).tanh() + click) * self.kick_amp * self.kick_vel * 0.95;
                self.kick_amp *= kick_dec;
                self.kick_pitch_env *= kick_pdec;
                self.kick_click_env *= kick_cdec;
            }

            // Ch1: Snare (Slightly Left)
            let mut snare_out = 0.0;
            if self.snare_body_env > 1e-5 || self.snare_noise_env > 1e-5 {
                self.snare_p1 += (snare_tone / self.sr).clamp(0.0, 0.45);
                self.snare_p2 += ((snare_tone * 1.58) / self.sr).clamp(0.0, 0.45);
                if self.snare_p1 >= 1.0 { self.snare_p1 -= 1.0; }
                if self.snare_p2 >= 1.0 { self.snare_p2 -= 1.0; }
                let shell = ((self.snare_p1 * TAU).sin() + 0.55 * (self.snare_p2 * TAU).sin()) * self.snare_body_env;
                let wires = self.snare_svf.process(noise, 1950.0 + 1600.0 * snare_snap, 1.4, SvfMode::Bp12, self.sr)
                    * self.snare_noise_env * (0.85 + 0.65 * snare_snap);
                snare_out = (shell * 0.65 + wires * 0.85) * self.snare_vel;
                self.snare_body_env *= snare_bdec;
                self.snare_noise_env *= snare_ndec;
            }

            // Ch2: 4-Burst Staggered Clap (Slightly Right)
            let mut clap_out = 0.0;
            if self.clap_active {
                let age_ms = self.clap_age_samps * 1000.0 / self.sr;
                let burst_idx = (age_ms / clap_burst_ms).floor();
                let burst_env = if burst_idx < 4.0 {
                    let local_ms = age_ms - burst_idx * clap_burst_ms;
                    (-local_ms / 4.2).exp()
                } else {
                    0.0
                };
                let env = (burst_env * 0.9 + self.clap_tail_env * 0.55).min(1.2);
                let bp = self.clap_svf.process(noise, 1320.0 + 450.0 * clap_spread, 2.1, SvfMode::Bp12, self.sr);
                clap_out = bp * env * self.clap_vel * 1.15;
                self.clap_age_samps += 1.0;
                if age_ms > clap_burst_ms * 3.0 {
                    self.clap_tail_env *= clap_tdec;
                }
                if self.clap_tail_env < 1e-5 && age_ms > clap_burst_ms * 4.5 {
                    self.clap_active = false;
                }
            }

            // Ch3: 6-Osc Metallic HiHat (Right)
            let mut hat_out = 0.0;
            if self.hat_env > 1e-5 {
                let base_hat = 310.0 + 180.0 * hat_metal;
                let mut metal = 0.0;
                for (k, &r) in HAT_RATIOS.iter().enumerate() {
                    let f = (base_hat * r).clamp(120.0, self.sr * 0.44);
                    self.hat_phases[k] += f / self.sr;
                    if self.hat_phases[k] >= 1.0 {
                        self.hat_phases[k] -= 1.0;
                    }
                    metal += if self.hat_phases[k] < 0.5 { 1.0 } else { -1.0 };
                }
                let raw_hat = metal * (0.14 + 0.12 * hat_metal) + noise * (0.45 - 0.20 * hat_metal);
                let hp = self.hat_svf.process(raw_hat, 5800.0 + 2600.0 * hat_metal, 1.35, SvfMode::Hp12, self.sr);
                hat_out = hp * self.hat_env * self.hat_vel * 0.85;
                self.hat_env *= if self.hat_open { hat_dec_open } else { hat_dec_closed };
            }

            // Ch4: 2-Op FM Percussion (Left)
            let mut fm_out = 0.0;
            if self.fm_amp_env > 1e-5 {
                let f_mod = (self.fm_base_hz * fm_ratio).clamp(20.0, self.sr * 0.44);
                self.fm_mod_phase += f_mod / self.sr;
                if self.fm_mod_phase >= 1.0 { self.fm_mod_phase -= 1.0; }
                let mod_sig = (self.fm_mod_phase * TAU).sin() * fm_index * self.fm_mod_env;

                let f_car = (self.fm_base_hz * (1.0 + 0.45 * self.fm_mod_env)).clamp(20.0, self.sr * 0.44);
                self.fm_car_phase += f_car / self.sr;
                if self.fm_car_phase >= 1.0 { self.fm_car_phase -= 1.0; }
                fm_out = (self.fm_car_phase * TAU + mod_sig).sin() * self.fm_amp_env * self.fm_vel * 0.80;
                self.fm_amp_env *= fm_adec;
                self.fm_mod_env *= fm_mdec;
            }

            // Ch5: Chaos Noise Hit (Wide Right)
            let mut chaos_out = 0.0;
            if self.chaos_env > 1e-5 {
                // Bounded nonlinear coupled chaos oscillator
                let r = 1.65 + 1.15 * chaos_amt;
                let nx = (r * self.chaos_x * (1.0 - self.chaos_x * self.chaos_x) + 0.32 * self.chaos_y + 0.15 * noise).tanh();
                let ny = (-0.82 * self.chaos_x + 0.55 * self.chaos_y).tanh();
                self.chaos_x = nx;
                self.chaos_y = ny;
                let fc = (520.0 + 4800.0 * self.chaos_env * (0.4 + 0.6 * chaos_amt)).clamp(80.0, self.sr * 0.42);
                let shaped = self.chaos_svf.process(nx * 0.75 + noise * 0.35, fc, 2.4, SvfMode::Bp12, self.sr);
                chaos_out = shaped * self.chaos_env * self.chaos_vel * 0.92;
                self.chaos_env *= chaos_dec;
            }

            // Stereo bus panning
            let pan_s = 0.25 * width;
            let mut l = kick_out
                + snare_out * (1.0 + pan_s)
                + clap_out * (1.0 - pan_s)
                + hat_out * (1.0 - 1.4 * pan_s)
                + fm_out * (1.0 + 1.3 * pan_s)
                + chaos_out * (1.0 - 1.2 * pan_s);
            let mut r = kick_out
                + snare_out * (1.0 - pan_s)
                + clap_out * (1.0 + pan_s)
                + hat_out * (1.0 + 1.4 * pan_s)
                + fm_out * (1.0 - 1.3 * pan_s)
                + chaos_out * (1.0 + 1.2 * pan_s);

            // Bus Bit / Sample-Rate Crunch
            if bit_crunch > 0.005 {
                self.crush_counter += 1.0;
                if self.crush_counter >= sr_div {
                    self.crush_counter -= sr_div;
                    self.crush_hold_l = (l * bit_steps).round() / bit_steps;
                    self.crush_hold_r = (r * bit_steps).round() / bit_steps;
                }
                l = l * (1.0 - bit_crunch) + self.crush_hold_l * bit_crunch;
                r = r * (1.0 - bit_crunch) + self.crush_hold_r * bit_crunch;
            }

            // Bus Tape Crunch (`Adaa1Tanh` + HF rolloff)
            if tape_crunch > 0.005 {
                let sat_l = self.tape_sat_l.process(l * tape_drive) / tape_drive.sqrt();
                let sat_r = self.tape_sat_r.process(r * tape_drive) / tape_drive.sqrt();
                self.tape_lp_l = (1.0 - tape_lp_a) * sat_l + tape_lp_a * self.tape_lp_l;
                self.tape_lp_r = (1.0 - tape_lp_a) * sat_r + tape_lp_a * self.tape_lp_r;
                l = l * (1.0 - tape_crunch) + self.tape_lp_l * tape_crunch;
                r = r * (1.0 - tape_crunch) + self.tape_lp_r * tape_crunch;
            }

            // Bus Punch (parallel glue compression)
            let peak = l.abs().max(r.abs());
            let coeff = if peak > self.bus_env { comp_att } else { comp_rel };
            self.bus_env += coeff * (peak - self.bus_env);
            let gr = if self.bus_env > 0.25 {
                (0.25 / self.bus_env).powf(0.45 * bus_punch)
            } else {
                1.0
            };
            let makeup = 1.0 + 0.55 * bus_punch;
            let master = self.gain_smooth.next();

            l = self.dc_l.process(l * gr * makeup * master);
            r = self.dc_r.process(r * gr * makeup * master);

            out_l[i] = soft_limit(l);
            out_r[i] = soft_limit(r);
        }
    }
}

// ============================================================================
// 3. SYMP TapeCat — Vintage 3-Head Magnetic Tape Echo
// ============================================================================

pub const TAPECAT_PARAM_COUNT: usize = 14;
pub const TAPECAT_PRESET_COUNT: usize = 10;

/// Power-of-two tape loop buffer (131072 samples = >1.36 s even at 96 kHz).
const TAPE_BUF_LEN: usize = 131_072;
const TAPE_BUF_MASK: usize = TAPE_BUF_LEN - 1;

pub mod tapecat_param {
    pub const TAPE_TIME_MS: u32 = 0;
    pub const HEAD1_ON: u32 = 1;
    pub const HEAD2_ON: u32 = 2;
    pub const HEAD3_ON: u32 = 3;
    pub const FEEDBACK: u32 = 4;
    pub const WOW_DEPTH: u32 = 5;
    pub const FLUTTER_DEPTH: u32 = 6;
    pub const TAPE_DRIVE: u32 = 7;
    pub const TAPE_TONE_HZ: u32 = 8;
    pub const TAPE_HISS: u32 = 9;
    pub const STEREO_SPREAD: u32 = 10;
    pub const LOW_CUT_HZ: u32 = 11;
    pub const DRY_WET: u32 = 12;
    pub const MASTER_GAIN_DB: u32 = 13;
}

pub const TAPECAT_PARAM_SPECS: [ParamSpec; TAPECAT_PARAM_COUNT] = [
    ParamSpec::new(tapecat_param::TAPE_TIME_MS, "Tape Time", "Transport", 80.0, 650.0, 320.0, "ms", false),
    ParamSpec::new(tapecat_param::HEAD1_ON, "Head 1 (Short)", "Heads", 0.0, 1.0, 1.0, "", true),
    ParamSpec::new(tapecat_param::HEAD2_ON, "Head 2 (Med)", "Heads", 0.0, 1.0, 1.0, "", true),
    ParamSpec::new(tapecat_param::HEAD3_ON, "Head 3 (Long)", "Heads", 0.0, 1.0, 1.0, "", true),
    ParamSpec::new(tapecat_param::FEEDBACK, "Feedback", "Feedback", 0.0, 1.15, 0.52, "", false),
    ParamSpec::new(tapecat_param::WOW_DEPTH, "Wow Depth", "Tape", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(tapecat_param::FLUTTER_DEPTH, "Flutter Depth", "Tape", 0.0, 1.0, 0.22, "", false),
    ParamSpec::new(tapecat_param::TAPE_DRIVE, "Tape Drive", "Tape", 0.5, 5.0, 1.8, "", false),
    ParamSpec::new(tapecat_param::TAPE_TONE_HZ, "Tape Tone", "Tone", 800.0, 11000.0, 4200.0, "Hz", false),
    ParamSpec::new(tapecat_param::TAPE_HISS, "Tape Hiss", "Tape", 0.0, 0.02, 0.002, "", false),
    ParamSpec::new(tapecat_param::STEREO_SPREAD, "Stereo Spread", "Stereo", 0.0, 1.0, 0.65, "", false),
    ParamSpec::new(tapecat_param::LOW_CUT_HZ, "Low Cut", "Tone", 20.0, 600.0, 95.0, "Hz", false),
    ParamSpec::new(tapecat_param::DRY_WET, "Dry/Wet", "Mix", 0.0, 1.0, 0.45, "", false),
    ParamSpec::new(tapecat_param::MASTER_GAIN_DB, "Master Gain", "Mix", -18.0, 12.0, 0.0, "dB", false),
];

#[derive(Debug, Clone, Copy)]
struct TapeCatPreset {
    name: &'static str,
    category: &'static str,
    params: [f32; TAPECAT_PARAM_COUNT],
}

const TAPECAT_PRESETS: [TapeCatPreset; TAPECAT_PRESET_COUNT] = [
    TapeCatPreset {
        name: "Classic Three-Head Echo",
        category: "Delay",
        params: [320.0, 1.0, 1.0, 1.0, 0.54, 0.26, 0.20, 1.8, 4200.0, 0.0018, 0.65, 95.0, 0.46, 0.0],
    },
    TapeCatPreset {
        name: "Vintage Rockabilly Slap",
        category: "Delay",
        params: [155.0, 0.0, 1.0, 0.0, 0.24, 0.18, 0.14, 2.2, 5200.0, 0.0015, 0.35, 110.0, 0.42, 0.0],
    },
    TapeCatPreset {
        name: "Dub Siren Self-Oscillation",
        category: "Delay",
        params: [440.0, 1.0, 0.0, 1.0, 1.08, 0.45, 0.32, 3.4, 2400.0, 0.0035, 0.80, 160.0, 0.62, -1.0],
    },
    TapeCatPreset {
        name: "Worn Cassette Drift",
        category: "Lo-Fi",
        params: [280.0, 1.0, 1.0, 0.0, 0.48, 0.78, 0.65, 2.9, 2600.0, 0.0065, 0.72, 130.0, 0.55, 0.0],
    },
    TapeCatPreset {
        name: "Warm Studio Double",
        category: "Delay",
        params: [110.0, 1.0, 0.0, 0.0, 0.18, 0.14, 0.10, 1.5, 6800.0, 0.0010, 0.85, 80.0, 0.38, 0.0],
    },
    TapeCatPreset {
        name: "Dark Analog Space Echo",
        category: "Delay",
        params: [520.0, 1.0, 1.0, 1.0, 0.78, 0.38, 0.28, 2.4, 1900.0, 0.0030, 0.88, 140.0, 0.56, 0.0],
    },
    TapeCatPreset {
        name: "Syncopated Head Trio",
        category: "Delay",
        params: [390.0, 1.0, 1.0, 1.0, 0.64, 0.22, 0.18, 1.9, 4800.0, 0.0016, 0.90, 100.0, 0.52, 0.0],
    },
    TapeCatPreset {
        name: "Saturated Tape Spring",
        category: "Delay",
        params: [185.0, 1.0, 1.0, 1.0, 0.72, 0.30, 0.42, 4.2, 3400.0, 0.0028, 0.55, 180.0, 0.50, -0.5],
    },
    TapeCatPreset {
        name: "Lo-Fi Attic Reel",
        category: "Lo-Fi",
        params: [350.0, 0.0, 1.0, 1.0, 0.66, 0.88, 0.74, 3.8, 1650.0, 0.0090, 0.60, 190.0, 0.58, -0.5],
    },
    TapeCatPreset {
        name: "Wide Stereo Ping-Pong Tape",
        category: "Delay",
        params: [480.0, 1.0, 0.0, 1.0, 0.62, 0.25, 0.20, 1.7, 5600.0, 0.0014, 1.00, 90.0, 0.50, 0.0],
    },
];

/// Vintage 3-Head Magnetic Tape Echo with independent head switches, Wow & Flutter LFOs,
/// `Adaa1Tanh` tape hysteresis saturation, HF rolloff, tape hiss, and self-oscillation.
#[derive(Clone)]
pub struct SympTapeCat {
    sr: f32,
    params: [f32; TAPECAT_PARAM_COUNT],
    buf_l: Box<[f32]>,
    buf_r: Box<[f32]>,
    write_idx: usize,
    wow_phase: f32,
    flutter_phase: f32,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
    tone_lp_l: f32,
    tone_lp_r: f32,
    hp_l: CytomicSvf,
    hp_r: CytomicSvf,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    hiss_lp: f32,
    fb_rms: f32,
    rng: DetRng,
    time_smooth: Smoother,
    mix_smooth: Smoother,
}

impl SympTapeCat {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut fx = Self {
            sr,
            params: TAPECAT_PRESETS[0].params,
            buf_l: vec![0.0_f32; TAPE_BUF_LEN].into_boxed_slice(),
            buf_r: vec![0.0_f32; TAPE_BUF_LEN].into_boxed_slice(),
            write_idx: 0,
            wow_phase: 0.0,
            flutter_phase: 0.0,
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
            tone_lp_l: 0.0,
            tone_lp_r: 0.0,
            hp_l: CytomicSvf::new(),
            hp_r: CytomicSvf::new(),
            dc_l: SrDcBlocker::new(sr, 18.0),
            dc_r: SrDcBlocker::new(sr, 18.0),
            hiss_lp: 0.0,
            fb_rms: 0.0,
            rng: DetRng::new(0x7A9E_CA71_0055_AAFF),
            time_smooth: Smoother::new(TAPECAT_PRESETS[0].params[tapecat_param::TAPE_TIME_MS as usize], 28.0, sr),
            mix_smooth: Smoother::new(TAPECAT_PRESETS[0].params[tapecat_param::DRY_WET as usize], 8.0, sr),
        };
        fx.load_preset(0);
        fx
    }
}

impl SympEffect for SympTapeCat {
    fn effect_id(&self) -> &'static str {
        "org.symp.fx.tapecat"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Reel3"
    }

    fn category(&self) -> &'static str {
        "Delay"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &TAPECAT_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        self.params.get(id as usize).copied().unwrap_or(0.0)
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < TAPECAT_PARAM_COUNT {
            let clamped = TAPECAT_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = clamped;
            if id == tapecat_param::TAPE_TIME_MS {
                self.time_smooth.set_target(clamped);
            } else if id == tapecat_param::DRY_WET {
                self.mix_smooth.set_target(clamped);
            }
        }
    }

    fn preset_count(&self) -> usize {
        TAPECAT_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(TAPECAT_PRESET_COUNT - 1);
        let p = &TAPECAT_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(TAPECAT_PRESET_COUNT - 1);
        self.params = TAPECAT_PRESETS[idx].params;
        self.time_smooth.reset(self.params[tapecat_param::TAPE_TIME_MS as usize]);
        self.mix_smooth.reset(self.params[tapecat_param::DRY_WET as usize]);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.dc_l.set_sample_rate(self.sr, 18.0);
        self.dc_r.set_sample_rate(self.sr, 18.0);
        self.time_smooth.set_time_ms(28.0, self.sr);
        self.mix_smooth.set_time_ms(8.0, self.sr);
    }

    fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write_idx = 0;
        self.wow_phase = 0.0;
        self.flutter_phase = 0.0;
        self.sat_l.clear();
        self.sat_r.clear();
        self.tone_lp_l = 0.0;
        self.tone_lp_r = 0.0;
        self.hp_l.clear();
        self.hp_r.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.hiss_lp = 0.0;
        self.fb_rms = 0.0;
        self.rng = DetRng::new(0x7A9E_CA71_0055_AAFF);
        self.time_smooth.reset(self.params[tapecat_param::TAPE_TIME_MS as usize]);
        self.mix_smooth.reset(self.params[tapecat_param::DRY_WET as usize]);
    }

    fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        let frames = l.len().min(r.len());
        let h1_on = self.params[tapecat_param::HEAD1_ON as usize] >= 0.5;
        let h2_on = self.params[tapecat_param::HEAD2_ON as usize] >= 0.5;
        let h3_on = self.params[tapecat_param::HEAD3_ON as usize] >= 0.5;
        // Fallback so at least head 2 sounds if all 3 switches are turned off
        let active_heads = (h1_on as u8 + h2_on as u8 + h3_on as u8).max(1) as f32;
        let head_norm = 1.0 / active_heads.sqrt();

        let fb = self.params[tapecat_param::FEEDBACK as usize];
        let wow_depth = self.params[tapecat_param::WOW_DEPTH as usize];
        let flutter_depth = self.params[tapecat_param::FLUTTER_DEPTH as usize];
        let drive = self.params[tapecat_param::TAPE_DRIVE as usize];
        let tone_a = lp_coeff_hz(self.params[tapecat_param::TAPE_TONE_HZ as usize], self.sr);
        let hiss_lvl = self.params[tapecat_param::TAPE_HISS as usize];
        let spread = self.params[tapecat_param::STEREO_SPREAD as usize];
        let low_cut = self.params[tapecat_param::LOW_CUT_HZ as usize];
        let master_gain = db_to_lin(self.params[tapecat_param::MASTER_GAIN_DB as usize]);
        let rms_coeff = 1.0 - one_pole_coeff(45.0, self.sr);

        let wow_inc = 0.62 / self.sr;
        let flutter_inc = 6.75 / self.sr;

        for i in 0..frames {
            let dry_l = l[i];
            let dry_r = r[i];

            let base_ms = self.time_smooth.next();
            let mix = self.mix_smooth.next();

            // Authentic Wow (slow capstan) & Flutter (fast pinch roller)
            self.wow_phase += wow_inc;
            if self.wow_phase >= 1.0 { self.wow_phase -= 1.0; }
            self.flutter_phase += flutter_inc;
            if self.flutter_phase >= 1.0 { self.flutter_phase -= 1.0; }

            let wow_ms = wow_depth * (2.6 * (self.wow_phase * TAU).sin() + 0.8 * (self.wow_phase * TAU * 2.0).cos());
            let flutter_ms = flutter_depth * (0.55 * (self.flutter_phase * TAU).sin() + 0.18 * (self.flutter_phase * TAU * 3.0).sin());
            let mod_ms = wow_ms + flutter_ms;

            // 3 Tape Heads (Short = 0.27x, Med = 0.58x, Long = 1.00x)
            let d1 = ((base_ms * 0.27 + mod_ms * 0.45) * 0.001 * self.sr).max(8.0);
            let d2 = ((base_ms * 0.58 + mod_ms * 0.75) * 0.001 * self.sr).max(16.0);
            let d3 = ((base_ms * 1.00 + mod_ms) * 0.001 * self.sr).max(24.0);

            let mut wet_l = 0.0_f32;
            let mut wet_r = 0.0_f32;

            if h1_on {
                let s1_l = read_hermite_pow2(&self.buf_l, self.write_idx, d1, TAPE_BUF_MASK);
                let s1_r = read_hermite_pow2(&self.buf_r, self.write_idx, d1 * (1.0 + 0.015 * spread), TAPE_BUF_MASK);
                wet_l += s1_l * (1.0 + 0.35 * spread);
                wet_r += s1_r * (1.0 - 0.35 * spread);
            }
            if h2_on || (!h1_on && !h3_on) {
                let s2_l = read_hermite_pow2(&self.buf_l, self.write_idx, d2, TAPE_BUF_MASK);
                let s2_r = read_hermite_pow2(&self.buf_r, self.write_idx, d2 * (1.0 - 0.012 * spread), TAPE_BUF_MASK);
                wet_l += s2_l;
                wet_r += s2_r;
            }
            if h3_on {
                let s3_l = read_hermite_pow2(&self.buf_l, self.write_idx, d3 * (1.0 - 0.018 * spread), TAPE_BUF_MASK);
                let s3_r = read_hermite_pow2(&self.buf_r, self.write_idx, d3, TAPE_BUF_MASK);
                wet_l += s3_l * (1.0 - 0.35 * spread);
                wet_r += s3_r * (1.0 + 0.35 * spread);
            }

            wet_l *= head_norm;
            wet_r *= head_norm;

            // Tape hiss floor (1-pole pink-ish filtered white noise)
            let white = self.rng.next_bipolar();
            self.hiss_lp = 0.25 * white + 0.75 * self.hiss_lp;
            let hiss = self.hiss_lp * hiss_lvl;

            // Dark HF rolloff + low-cut + DC blocker in feedback loop
            self.tone_lp_l = (1.0 - tone_a) * wet_l + tone_a * self.tone_lp_l;
            self.tone_lp_r = (1.0 - tone_a) * wet_r + tone_a * self.tone_lp_r;
            let filt_l = self.dc_l.process(self.hp_l.process(self.tone_lp_l, low_cut, 0.707, SvfMode::Hp12, self.sr));
            let filt_r = self.dc_r.process(self.hp_r.process(self.tone_lp_r, low_cut, 0.707, SvfMode::Hp12, self.sr));

            // Gentle RMS auto-leveler for stable self-oscillation up to fb = 1.15
            let energy = 0.5 * (filt_l * filt_l + filt_r * filt_r);
            self.fb_rms += rms_coeff * (energy - self.fb_rms);
            let auto_trim = 1.0 / (1.0 + 1.35 * self.fb_rms.sqrt());
            let fb_eff = fb * auto_trim;

            // Cross-feed slightly when stereo spread is high for ping-pong motion
            let cross = 0.28 * spread;
            let fb_l = filt_l * (1.0 - cross) + filt_r * cross;
            let fb_r = filt_r * (1.0 - cross) + filt_l * cross;

            // Magnetic tape hysteresis saturation (`Adaa1Tanh` with slight magnetic bias)
            let bias = 0.04;
            let write_l = self.sat_l.process((dry_l + fb_l * fb_eff + hiss) * drive + bias) - bias.tanh();
            let write_r = self.sat_r.process((dry_r + fb_r * fb_eff - hiss) * drive + bias) - bias.tanh();

            self.buf_l[self.write_idx] = write_l;
            self.buf_r[self.write_idx] = write_r;
            self.write_idx = (self.write_idx + 1) & TAPE_BUF_MASK;

            let out_l = (dry_l * (1.0 - mix) + (filt_l + hiss) * mix) * master_gain;
            let out_r = (dry_r * (1.0 - mix) + (filt_r - hiss) * mix) * master_gain;
            l[i] = soft_limit(out_l);
            r[i] = soft_limit(out_r);
        }
    }
}

// ============================================================================
// 4. SYMP Pump — Rhythmic Sidechain Volume & Filter Shaper
// ============================================================================

pub const PUMP_PARAM_COUNT: usize = 13;
pub const PUMP_PRESET_COUNT: usize = 10;

/// Selectable rhythmic sidechain curve shapes for [`SympPump`].
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PumpCurve {
    Classic4x4 = 0,
    DeepHouse = 1,
    TranceGate = 2,
    Syncopated = 3,
    ReverseSwell = 4,
    HalfTime = 5,
}

impl PumpCurve {
    #[inline]
    pub fn from_f32(v: f32) -> Self {
        match v.round().clamp(0.0, 5.0) as u32 {
            0 => Self::Classic4x4,
            1 => Self::DeepHouse,
            2 => Self::TranceGate,
            3 => Self::Syncopated,
            4 => Self::ReverseSwell,
            _ => Self::HalfTime,
        }
    }
}

pub mod pump_param {
    pub const CURVE_SHAPE: u32 = 0;
    pub const TEMPO_BPM: u32 = 1;
    pub const RATE_DIV: u32 = 2;
    pub const DEPTH: u32 = 3;
    pub const TENSION: u32 = 4;
    pub const PHASE: u32 = 5;
    pub const ATTACK_MS: u32 = 6;
    pub const RELEASE_MS: u32 = 7;
    pub const FILTER_DUCK: u32 = 8;
    pub const FILTER_CUTOFF_HZ: u32 = 9;
    pub const BAND_MODE: u32 = 10;
    pub const SPLIT_FREQ_HZ: u32 = 11;
    pub const DRY_WET: u32 = 12;
}

pub const PUMP_PARAM_SPECS: [ParamSpec; PUMP_PARAM_COUNT] = [
    ParamSpec::new(pump_param::CURVE_SHAPE, "Curve Shape", "Curve", 0.0, 5.0, 0.0, "", true),
    ParamSpec::new(pump_param::TEMPO_BPM, "Tempo", "Sync", 60.0, 200.0, 124.0, "BPM", false),
    ParamSpec::new(pump_param::RATE_DIV, "Rate Div", "Sync", 0.0, 4.0, 0.0, "", true),
    ParamSpec::new(pump_param::DEPTH, "Depth", "Curve", 0.0, 1.0, 0.78, "", false),
    ParamSpec::new(pump_param::TENSION, "Tension", "Curve", -1.0, 1.0, 0.15, "", false),
    ParamSpec::new(pump_param::PHASE, "Phase", "Sync", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(pump_param::ATTACK_MS, "Attack Smooth", "Env", 0.5, 40.0, 4.0, "ms", false),
    ParamSpec::new(pump_param::RELEASE_MS, "Release Smooth", "Env", 2.0, 120.0, 18.0, "ms", false),
    ParamSpec::new(pump_param::FILTER_DUCK, "Filter Duck", "Filter", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(pump_param::FILTER_CUTOFF_HZ, "Filter Cutoff", "Filter", 150.0, 16000.0, 12000.0, "Hz", false),
    ParamSpec::new(pump_param::BAND_MODE, "Band Mode", "Multiband", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(pump_param::SPLIT_FREQ_HZ, "Split Freq", "Multiband", 80.0, 600.0, 220.0, "Hz", false),
    ParamSpec::new(pump_param::DRY_WET, "Dry/Wet", "Mix", 0.0, 1.0, 1.0, "", false),
];

#[derive(Debug, Clone, Copy)]
struct PumpPreset {
    name: &'static str,
    category: &'static str,
    params: [f32; PUMP_PARAM_COUNT],
}

const PUMP_PRESETS: [PumpPreset; PUMP_PRESET_COUNT] = [
    PumpPreset {
        name: "Classic Four-On-Floor",
        category: "Dynamics",
        params: [0.0, 124.0, 0.0, 0.82, 0.18, 0.0, 3.5, 16.0, 0.25, 14000.0, 0.0, 220.0, 1.0],
    },
    PumpPreset {
        name: "Deep House Bass Pump",
        category: "Dynamics",
        params: [1.0, 120.0, 0.0, 0.86, -0.15, 0.0, 4.0, 22.0, 0.45, 9500.0, 0.0, 240.0, 1.0],
    },
    PumpPreset {
        name: "Trance Gate Chopper",
        category: "Dynamics",
        params: [2.0, 138.0, 2.0, 0.92, 0.30, 0.0, 2.0, 10.0, 0.50, 11000.0, 0.0, 200.0, 0.92],
    },
    PumpPreset {
        name: "Syncopated Funk Bounce",
        category: "Dynamics",
        params: [3.0, 116.0, 2.0, 0.72, 0.05, 0.0, 3.0, 14.0, 0.38, 10500.0, 0.0, 220.0, 0.90],
    },
    PumpPreset {
        name: "Reverse Pad Swell",
        category: "Dynamics",
        params: [4.0, 118.0, 2.0, 0.88, 0.40, 0.0, 8.0, 32.0, 0.65, 13000.0, 0.0, 260.0, 1.0],
    },
    PumpPreset {
        name: "Half-Time Sub Drop",
        category: "Dynamics",
        params: [5.0, 140.0, 2.0, 0.84, 0.22, 0.0, 5.0, 28.0, 0.42, 8500.0, 0.0, 200.0, 1.0],
    },
    PumpPreset {
        name: "Sub-Only Kick Pocket",
        category: "Dynamics",
        params: [0.0, 128.0, 0.0, 0.90, 0.10, 0.0, 3.0, 14.0, 0.10, 12000.0, 1.0, 190.0, 1.0],
    },
    PumpPreset {
        name: "Filter Duck Sweep",
        category: "Filter",
        params: [1.0, 126.0, 1.0, 0.68, 0.25, 0.0, 4.5, 20.0, 0.88, 12500.0, 0.0, 220.0, 0.95],
    },
    PumpPreset {
        name: "Gentle Mix Glue",
        category: "Dynamics",
        params: [0.0, 122.0, 0.0, 0.36, -0.25, 0.0, 6.0, 26.0, 0.15, 15000.0, 0.0, 220.0, 0.85],
    },
    PumpPreset {
        name: "Stutter Synth Gate",
        category: "Dynamics",
        params: [2.0, 132.0, 3.0, 0.85, 0.35, 0.125, 1.8, 9.0, 0.55, 10000.0, 0.0, 240.0, 0.92],
    },
];

/// Tempo-synced rhythmic sidechain volume & filter shaper with 6 curves,
/// attack/release envelope smoothing, filter-duck coupling, and multiband bass-only mode.
#[derive(Clone)]
pub struct SympPump {
    sr: f32,
    params: [f32; PUMP_PARAM_COUNT],
    cycle_phase: f32,
    env_gain: f32,
    // Filter-duck stereo SVF
    duck_svf_l: CytomicSvf,
    duck_svf_r: CytomicSvf,
    // Multiband 2-way crossover SVFs
    xover_lp_l: CytomicSvf,
    xover_lp_r: CytomicSvf,
    xover_hp_l: CytomicSvf,
    xover_hp_r: CytomicSvf,
    depth_smooth: Smoother,
    mix_smooth: Smoother,
}

impl SympPump {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut fx = Self {
            sr,
            params: PUMP_PRESETS[0].params,
            cycle_phase: 0.0,
            env_gain: 1.0,
            duck_svf_l: CytomicSvf::new(),
            duck_svf_r: CytomicSvf::new(),
            xover_lp_l: CytomicSvf::new(),
            xover_lp_r: CytomicSvf::new(),
            xover_hp_l: CytomicSvf::new(),
            xover_hp_r: CytomicSvf::new(),
            depth_smooth: Smoother::new(PUMP_PRESETS[0].params[pump_param::DEPTH as usize], 6.0, sr),
            mix_smooth: Smoother::new(PUMP_PRESETS[0].params[pump_param::DRY_WET as usize], 6.0, sr),
        };
        fx.load_preset(0);
        fx
    }

    /// Evaluate normalized gain multiplier `0.0..=1.0` for cycle position `p` in `0.0..1.0`.
    #[inline]
    fn eval_curve(curve: PumpCurve, p: f32, tension: f32) -> f32 {
        let exp = 2.0_f32.powf(tension * 1.4);
        match curve {
            PumpCurve::Classic4x4 => {
                // Fast dip at beat 0, smooth curved recovery
                if p < 0.04 {
                    1.0 - (p / 0.04)
                } else {
                    let x = ((p - 0.04) / 0.96).clamp(0.0, 1.0);
                    x.powf(exp)
                }
            }
            PumpCurve::DeepHouse => {
                // Tight dip + fast S-curve rebound
                if p < 0.05 {
                    0.05
                } else {
                    let x = ((p - 0.05) / 0.95).clamp(0.0, 1.0);
                    let s = x * x * (3.0 - 2.0 * x);
                    s.powf(exp * 0.75)
                }
            }
            PumpCurve::TranceGate => {
                const GATE_STEPS: [f32; 8] = [1.0, 0.08, 1.0, 1.0, 0.08, 1.0, 0.85, 0.12];
                let idx = ((p * 8.0) as usize).min(7);
                let frac = (p * 8.0) - idx as f32;
                let g = GATE_STEPS[idx];
                if g > 0.5 {
                    // Crisp gate decay within active step
                    (1.0 - 0.35 * frac.powf(exp)).clamp(0.1, 1.0)
                } else {
                    g
                }
            }
            PumpCurve::Syncopated => {
                // Two uneven dips at 0.0 and 0.625
                let local = if p < 0.625 {
                    p / 0.625
                } else {
                    (p - 0.625) / 0.375
                };
                if local < 0.06 {
                    0.1
                } else {
                    ((local - 0.06) / 0.94).clamp(0.0, 1.0).powf(exp)
                }
            }
            PumpCurve::ReverseSwell => {
                // Rises gradually across the whole bar, drops sharply at end
                if p > 0.95 {
                    (1.0 - p) / 0.05
                } else {
                    (p / 0.95).powf(exp * 1.35)
                }
            }
            PumpCurve::HalfTime => {
                // Long dramatic hold down, then wide bloom
                if p < 0.22 {
                    0.06
                } else {
                    let x = ((p - 0.22) / 0.78).clamp(0.0, 1.0);
                    x.powf(exp)
                }
            }
        }
    }
}

impl SympEffect for SympPump {
    fn effect_id(&self) -> &'static str {
        "org.symp.fx.pump"
    }

    fn display_name(&self) -> &'static str {
        "SYMP SidePulse"
    }

    fn category(&self) -> &'static str {
        "Dynamics"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &PUMP_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        self.params.get(id as usize).copied().unwrap_or(0.0)
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < PUMP_PARAM_COUNT {
            let clamped = PUMP_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = clamped;
            if id == pump_param::DEPTH {
                self.depth_smooth.set_target(clamped);
            } else if id == pump_param::DRY_WET {
                self.mix_smooth.set_target(clamped);
            }
        }
    }

    fn preset_count(&self) -> usize {
        PUMP_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(PUMP_PRESET_COUNT - 1);
        let p = &PUMP_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(PUMP_PRESET_COUNT - 1);
        self.params = PUMP_PRESETS[idx].params;
        self.depth_smooth.reset(self.params[pump_param::DEPTH as usize]);
        self.mix_smooth.reset(self.params[pump_param::DRY_WET as usize]);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.depth_smooth.set_time_ms(6.0, self.sr);
        self.mix_smooth.set_time_ms(6.0, self.sr);
    }

    fn reset(&mut self) {
        self.cycle_phase = 0.0;
        self.env_gain = 1.0;
        self.duck_svf_l.clear();
        self.duck_svf_r.clear();
        self.xover_lp_l.clear();
        self.xover_lp_r.clear();
        self.xover_hp_l.clear();
        self.xover_hp_r.clear();
        self.depth_smooth.reset(self.params[pump_param::DEPTH as usize]);
        self.mix_smooth.reset(self.params[pump_param::DRY_WET as usize]);
    }

    fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        let frames = l.len().min(r.len());
        let curve = PumpCurve::from_f32(self.params[pump_param::CURVE_SHAPE as usize]);
        let tempo = self.params[pump_param::TEMPO_BPM as usize];
        let rate_div = self.params[pump_param::RATE_DIV as usize].round() as u32;
        // Beats per cycle: 0=1/4 (1 beat), 1=1/8 (0.5), 2=1/2 (2.0), 3=1/16 (0.25), 4=1 Bar (4.0)
        let beats_per_cycle = match rate_div {
            0 => 1.0,
            1 => 0.5,
            2 => 2.0,
            3 => 0.25,
            _ => 4.0,
        };
        let cycle_hz = (tempo / 60.0) / beats_per_cycle;
        let phase_inc = (cycle_hz / self.sr).clamp(1e-6, 0.25);

        let tension = self.params[pump_param::TENSION as usize];
        let phase_off = self.params[pump_param::PHASE as usize];
        let att_c = 1.0 - one_pole_coeff(self.params[pump_param::ATTACK_MS as usize], self.sr);
        let rel_c = 1.0 - one_pole_coeff(self.params[pump_param::RELEASE_MS as usize], self.sr);
        let filter_duck = self.params[pump_param::FILTER_DUCK as usize];
        let base_cutoff = self.params[pump_param::FILTER_CUTOFF_HZ as usize];
        let bass_only = self.params[pump_param::BAND_MODE as usize] >= 0.5;
        let split_hz = self.params[pump_param::SPLIT_FREQ_HZ as usize];

        for i in 0..frames {
            let dry_l = l[i];
            let dry_r = r[i];

            let depth = self.depth_smooth.next();
            let mix = self.mix_smooth.next();

            let p = (self.cycle_phase + phase_off).fract();
            let raw_curve = Self::eval_curve(curve, p, tension);
            let target_gain = 1.0 - depth * (1.0 - raw_curve);

            // Asymmetric attack (ducking down) vs release (recovering up) smoothing
            let coeff = if target_gain < self.env_gain { att_c } else { rel_c };
            self.env_gain += coeff * (target_gain - self.env_gain);

            self.cycle_phase += phase_inc;
            if self.cycle_phase >= 1.0 {
                self.cycle_phase -= 1.0;
            }

            let duck_amount = (1.0 - self.env_gain).clamp(0.0, 1.0);
            let fc = (base_cutoff * (1.0 - 0.90 * filter_duck * duck_amount)).clamp(120.0, self.sr * 0.44);

            let (wet_l, wet_r) = if bass_only {
                let low_l = self.xover_lp_l.process(dry_l, split_hz, 0.707, SvfMode::Lp12, self.sr);
                let low_r = self.xover_lp_r.process(dry_r, split_hz, 0.707, SvfMode::Lp12, self.sr);
                let high_l = self.xover_hp_l.process(dry_l, split_hz, 0.707, SvfMode::Hp12, self.sr);
                let high_r = self.xover_hp_r.process(dry_r, split_hz, 0.707, SvfMode::Hp12, self.sr);
                (low_l * self.env_gain + high_l, low_r * self.env_gain + high_r)
            } else {
                let fl = if filter_duck > 0.005 {
                    self.duck_svf_l.process(dry_l, fc, 0.78, SvfMode::Lp12, self.sr)
                } else {
                    dry_l
                };
                let fr = if filter_duck > 0.005 {
                    self.duck_svf_r.process(dry_r, fc, 0.78, SvfMode::Lp12, self.sr)
                } else {
                    dry_r
                };
                (fl * self.env_gain, fr * self.env_gain)
            };

            l[i] = soft_limit(dry_l * (1.0 - mix) + wet_l * mix);
            r[i] = soft_limit(dry_r * (1.0 - mix) + wet_r * mix);
        }
    }
}

// ============================================================================
// 5. SYMP TimeZone — Boutique Time-Warp Granular Space & Diffusion Reverb
// ============================================================================

pub const TIMEZONE_PARAM_COUNT: usize = 14;
pub const TIMEZONE_PRESET_COUNT: usize = 10;

/// Granular capture buffer (65536 samples = ~682 ms at 96 kHz, ~1.36 s at 48 kHz).
const TZ_GRAIN_BUF_LEN: usize = 65_536;
const TZ_GRAIN_BUF_MASK: usize = TZ_GRAIN_BUF_LEN - 1;

/// Pre-delay ring buffer (32768 samples = >340 ms at 96 kHz).
const TZ_PREDELAY_LEN: usize = 32_768;
const TZ_PREDELAY_MASK: usize = TZ_PREDELAY_LEN - 1;

/// 8-channel modulated Hadamard diffusion tank.
const TZ_FDN_CH: usize = 8;
const TZ_FDN_LINE_LEN: usize = 8192;
const TZ_FDN_LINE_MASK: usize = TZ_FDN_LINE_LEN - 1;
const TZ_HADAMARD_NORM: f32 = 0.353_553_4; // 1 / sqrt(8)

/// Mutually prime base delay lengths at 48 kHz (ms range ~22 ms .. ~64 ms).
const TZ_BASE_DELAYS_48K: [f32; TZ_FDN_CH] = [
    1061.0, 1283.0, 1511.0, 1777.0, 2069.0, 2381.0, 2713.0, 3067.0,
];

pub mod timezone_param {
    pub const DECAY: u32 = 0;
    pub const PRE_DELAY_MS: u32 = 1;
    pub const GRAIN_SIZE_MS: u32 = 2;
    pub const PITCH_SHIFT_ST: u32 = 3;
    pub const GRAIN_MIX: u32 = 4;
    pub const REVERSE_MIX: u32 = 5;
    pub const TIME_WARP: u32 = 6;
    pub const MOD_DEPTH: u32 = 7;
    pub const MOD_RATE_HZ: u32 = 8;
    pub const HF_DAMP: u32 = 9;
    pub const LOW_CUT_HZ: u32 = 10;
    pub const STEREO_WARP: u32 = 11;
    pub const FREEZE: u32 = 12;
    pub const DRY_WET: u32 = 13;
}

pub const TIMEZONE_PARAM_SPECS: [ParamSpec; TIMEZONE_PARAM_COUNT] = [
    ParamSpec::new(timezone_param::DECAY, "Decay", "Space", 0.10, 0.98, 0.74, "", false),
    ParamSpec::new(timezone_param::PRE_DELAY_MS, "Pre-Delay", "Space", 0.0, 250.0, 18.0, "ms", false),
    ParamSpec::new(timezone_param::GRAIN_SIZE_MS, "Grain Size", "Grains", 25.0, 220.0, 85.0, "ms", false),
    ParamSpec::new(timezone_param::PITCH_SHIFT_ST, "Pitch Shift", "Grains", -12.0, 12.0, 12.0, "st", false),
    ParamSpec::new(timezone_param::GRAIN_MIX, "Grain Mix", "Grains", 0.0, 1.0, 0.48, "", false),
    ParamSpec::new(timezone_param::REVERSE_MIX, "Reverse Mix", "Grains", 0.0, 1.0, 0.25, "", false),
    ParamSpec::new(timezone_param::TIME_WARP, "Time Warp", "Grains", 0.0, 1.0, 0.35, "", false),
    ParamSpec::new(timezone_param::MOD_DEPTH, "Mod Depth", "Tank", 0.0, 1.0, 0.38, "", false),
    ParamSpec::new(timezone_param::MOD_RATE_HZ, "Mod Rate", "Tank", 0.05, 4.0, 0.55, "Hz", false),
    ParamSpec::new(timezone_param::HF_DAMP, "HF Damp", "Tone", 0.0, 1.0, 0.42, "", false),
    ParamSpec::new(timezone_param::LOW_CUT_HZ, "Low Cut", "Tone", 20.0, 600.0, 110.0, "Hz", false),
    ParamSpec::new(timezone_param::STEREO_WARP, "Stereo Warp", "Stereo", 0.0, 1.0, 0.75, "", false),
    ParamSpec::new(timezone_param::FREEZE, "Freeze", "Tank", 0.0, 1.0, 0.0, "", true),
    ParamSpec::new(timezone_param::DRY_WET, "Dry/Wet", "Mix", 0.0, 1.0, 0.52, "", false),
];

#[derive(Debug, Clone, Copy)]
struct TimeZonePreset {
    name: &'static str,
    category: &'static str,
    params: [f32; TIMEZONE_PARAM_COUNT],
}

const TIMEZONE_PRESETS: [TimeZonePreset; TIMEZONE_PRESET_COUNT] = [
    TimeZonePreset {
        name: "Cosmic Octave Shimmer",
        category: "Reverb",
        params: [0.86, 22.0, 95.0, 12.0, 0.62, 0.20, 0.42, 0.45, 0.48, 0.32, 120.0, 0.82, 0.0, 0.58],
    },
    TimeZonePreset {
        name: "Time-Stretched Cathedral",
        category: "Reverb",
        params: [0.92, 38.0, 160.0, 0.0, 0.45, 0.15, 0.65, 0.36, 0.35, 0.48, 95.0, 0.86, 0.0, 0.60],
    },
    TimeZonePreset {
        name: "Reverse Grain Cloud",
        category: "Granular",
        params: [0.78, 12.0, 115.0, 0.0, 0.78, 0.92, 0.55, 0.42, 0.62, 0.38, 130.0, 0.88, 0.0, 0.62],
    },
    TimeZonePreset {
        name: "Fifths Harmonic Halo",
        category: "Reverb",
        params: [0.84, 24.0, 88.0, 7.0, 0.58, 0.25, 0.38, 0.48, 0.52, 0.35, 115.0, 0.80, 0.0, 0.56],
    },
    TimeZonePreset {
        name: "Dark Sub-Octave Cavern",
        category: "Reverb",
        params: [0.88, 30.0, 140.0, -12.0, 0.56, 0.18, 0.48, 0.32, 0.28, 0.72, 65.0, 0.72, 0.0, 0.55],
    },
    TimeZonePreset {
        name: "Frozen Crystal Drone",
        category: "Ambient",
        params: [0.94, 15.0, 130.0, 12.0, 0.68, 0.40, 0.50, 0.52, 0.40, 0.28, 140.0, 0.92, 1.0, 0.66],
    },
    TimeZonePreset {
        name: "Glassy Diffusion Plate",
        category: "Reverb",
        params: [0.72, 8.0, 55.0, 0.0, 0.22, 0.05, 0.18, 0.30, 0.75, 0.26, 150.0, 0.78, 0.0, 0.46],
    },
    TimeZonePreset {
        name: "Micro-Grain Swirl",
        category: "Granular",
        params: [0.76, 16.0, 42.0, 5.0, 0.75, 0.55, 0.78, 0.68, 1.35, 0.40, 135.0, 0.94, 0.0, 0.58],
    },
    TimeZonePreset {
        name: "Vintage Hall Bloom",
        category: "Reverb",
        params: [0.80, 28.0, 110.0, 0.0, 0.30, 0.10, 0.25, 0.40, 0.45, 0.55, 100.0, 0.68, 0.0, 0.48],
    },
    TimeZonePreset {
        name: "Infinite Warp Horizon",
        category: "Ambient",
        params: [0.96, 45.0, 185.0, 12.0, 0.72, 0.60, 0.85, 0.62, 0.32, 0.36, 110.0, 0.96, 0.0, 0.68],
    },
];

#[derive(Debug, Clone, Copy)]
struct MicroGrain {
    phase: f32,
    read_pos: f32,
    rate: f32,
    reverse: bool,
    pan: f32,
}

impl MicroGrain {
    const fn new(phase: f32, pan: f32) -> Self {
        Self {
            phase,
            read_pos: 0.0,
            rate: 1.0,
            reverse: false,
            pan,
        }
    }
}

/// Boutique Time-Warp Granular Space & 8-Channel Modulated Hadamard Diffusion Reverb.
#[derive(Clone)]
pub struct SympTimeZone {
    sr: f32,
    params: [f32; TIMEZONE_PARAM_COUNT],

    // Pre-delay stereo ring buffer
    pre_l: Box<[f32]>,
    pre_r: Box<[f32]>,
    pre_idx: usize,

    // Granular stereo capture buffer & 4 overlapping micro-grains
    grain_l: Box<[f32]>,
    grain_r: Box<[f32]>,
    grain_write: usize,
    grains: [MicroGrain; 4],

    // 8-channel modulated Hadamard FDN tank
    fdn_buf: Box<[f32]>, // TZ_FDN_CH * TZ_FDN_LINE_LEN
    fdn_idx: [usize; TZ_FDN_CH],
    fdn_lp: [f32; TZ_FDN_CH],
    fdn_lfo_phase: [f32; TZ_FDN_CH],
    fdn_sat: [Adaa1Tanh; TZ_FDN_CH],

    hp_l: CytomicSvf,
    hp_r: CytomicSvf,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    rng: DetRng,
    mix_smooth: Smoother,
    pre_smooth: Smoother,
}

impl SympTimeZone {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let mut lfo_phase = [0.0_f32; TZ_FDN_CH];
        for (k, p) in lfo_phase.iter_mut().enumerate() {
            *p = (k as f32) / (TZ_FDN_CH as f32);
        }
        let mut fx = Self {
            sr,
            params: TIMEZONE_PRESETS[0].params,
            pre_l: vec![0.0_f32; TZ_PREDELAY_LEN].into_boxed_slice(),
            pre_r: vec![0.0_f32; TZ_PREDELAY_LEN].into_boxed_slice(),
            pre_idx: 0,
            grain_l: vec![0.0_f32; TZ_GRAIN_BUF_LEN].into_boxed_slice(),
            grain_r: vec![0.0_f32; TZ_GRAIN_BUF_LEN].into_boxed_slice(),
            grain_write: 0,
            grains: [
                MicroGrain::new(0.00, 0.25),
                MicroGrain::new(0.25, 0.75),
                MicroGrain::new(0.50, 0.35),
                MicroGrain::new(0.75, 0.65),
            ],
            fdn_buf: vec![0.0_f32; TZ_FDN_CH * TZ_FDN_LINE_LEN].into_boxed_slice(),
            fdn_idx: [0; TZ_FDN_CH],
            fdn_lp: [0.0; TZ_FDN_CH],
            fdn_lfo_phase: lfo_phase,
            fdn_sat: [Adaa1Tanh::new(); TZ_FDN_CH],
            hp_l: CytomicSvf::new(),
            hp_r: CytomicSvf::new(),
            dc_l: SrDcBlocker::new(sr, 18.0),
            dc_r: SrDcBlocker::new(sr, 18.0),
            rng: DetRng::new(0x714E_204E_CAFE_BABE),
            mix_smooth: Smoother::new(TIMEZONE_PRESETS[0].params[timezone_param::DRY_WET as usize], 8.0, sr),
            pre_smooth: Smoother::new(TIMEZONE_PRESETS[0].params[timezone_param::PRE_DELAY_MS as usize], 15.0, sr),
        };
        fx.load_preset(0);
        fx
    }

    #[inline]
    fn respawn_grain(&mut self, idx: usize, grain_samps: f32, base_rate: f32, rev_mix: f32, warp: f32, stereo_warp: f32) {
        let u1 = (self.rng.next_bipolar() + 1.0) * 0.5;
        let u2 = self.rng.next_bipolar();
        let rev = u1 < rev_mix;
        let detune = 1.0 + u2 * 0.018 * stereo_warp;
        let jitter_delay = grain_samps * (0.35 + 1.8 * warp * u1) + 64.0;
        let start = (self.grain_write as f32 - jitter_delay).rem_euclid(TZ_GRAIN_BUF_LEN as f32);
        let pan = (0.5 + u2 * 0.42 * stereo_warp).clamp(0.08, 0.92);
        self.grains[idx] = MicroGrain {
            phase: 0.0,
            read_pos: start,
            rate: (base_rate * detune).clamp(0.25, 2.5),
            reverse: rev,
            pan,
        };
    }

    #[inline]
    fn read_grain_linear(buf: &[f32], pos: f32) -> f32 {
        let wrapped = pos.rem_euclid(TZ_GRAIN_BUF_LEN as f32);
        let i0 = (wrapped as usize) & TZ_GRAIN_BUF_MASK;
        let i1 = (i0 + 1) & TZ_GRAIN_BUF_MASK;
        let frac = wrapped - wrapped.floor();
        buf[i0] + frac * (buf[i1] - buf[i0])
    }
}

impl SympEffect for SympTimeZone {
    fn effect_id(&self) -> &'static str {
        "org.symp.fx.timezone"
    }

    fn display_name(&self) -> &'static str {
        "SYMP ChronoVerb"
    }

    fn category(&self) -> &'static str {
        "Reverb"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &TIMEZONE_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        self.params.get(id as usize).copied().unwrap_or(0.0)
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx < TIMEZONE_PARAM_COUNT {
            let clamped = TIMEZONE_PARAM_SPECS[idx].clamp(value);
            self.params[idx] = clamped;
            if id == timezone_param::DRY_WET {
                self.mix_smooth.set_target(clamped);
            } else if id == timezone_param::PRE_DELAY_MS {
                self.pre_smooth.set_target(clamped);
            }
        }
    }

    fn preset_count(&self) -> usize {
        TIMEZONE_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(TIMEZONE_PRESET_COUNT - 1);
        let p = &TIMEZONE_PRESETS[idx];
        PresetMeta {
            index: idx,
            name: p.name,
            category: p.category,
            author: "SYMP",
        }
    }

    fn load_preset(&mut self, index: usize) {
        let idx = index.min(TIMEZONE_PRESET_COUNT - 1);
        self.params = TIMEZONE_PRESETS[idx].params;
        self.mix_smooth.reset(self.params[timezone_param::DRY_WET as usize]);
        self.pre_smooth.reset(self.params[timezone_param::PRE_DELAY_MS as usize]);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.dc_l.set_sample_rate(self.sr, 18.0);
        self.dc_r.set_sample_rate(self.sr, 18.0);
        self.mix_smooth.set_time_ms(8.0, self.sr);
        self.pre_smooth.set_time_ms(15.0, self.sr);
    }

    fn reset(&mut self) {
        self.pre_l.fill(0.0);
        self.pre_r.fill(0.0);
        self.pre_idx = 0;
        self.grain_l.fill(0.0);
        self.grain_r.fill(0.0);
        self.grain_write = 0;
        self.grains = [
            MicroGrain::new(0.00, 0.25),
            MicroGrain::new(0.25, 0.75),
            MicroGrain::new(0.50, 0.35),
            MicroGrain::new(0.75, 0.65),
        ];
        self.fdn_buf.fill(0.0);
        self.fdn_idx = [0; TZ_FDN_CH];
        self.fdn_lp = [0.0; TZ_FDN_CH];
        for (k, p) in self.fdn_lfo_phase.iter_mut().enumerate() {
            *p = (k as f32) / (TZ_FDN_CH as f32);
        }
        for s in &mut self.fdn_sat {
            s.clear();
        }
        self.hp_l.clear();
        self.hp_r.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.rng = DetRng::new(0x714E_204E_CAFE_BABE);
        self.mix_smooth.reset(self.params[timezone_param::DRY_WET as usize]);
        self.pre_smooth.reset(self.params[timezone_param::PRE_DELAY_MS as usize]);
    }

    fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]) {
        let frames = l.len().min(r.len());
        let decay_param = self.params[timezone_param::DECAY as usize];
        let grain_ms = self.params[timezone_param::GRAIN_SIZE_MS as usize];
        let pitch_st = self.params[timezone_param::PITCH_SHIFT_ST as usize];
        let grain_mix = self.params[timezone_param::GRAIN_MIX as usize];
        let rev_mix = self.params[timezone_param::REVERSE_MIX as usize];
        let time_warp = self.params[timezone_param::TIME_WARP as usize];
        let mod_depth = self.params[timezone_param::MOD_DEPTH as usize];
        let mod_rate = self.params[timezone_param::MOD_RATE_HZ as usize];
        let hf_damp = self.params[timezone_param::HF_DAMP as usize];
        let low_cut = self.params[timezone_param::LOW_CUT_HZ as usize];
        let stereo_warp = self.params[timezone_param::STEREO_WARP as usize];
        let freeze = self.params[timezone_param::FREEZE as usize] >= 0.5;

        let sr_scale = (self.sr / 48_000.0).clamp(0.5, 2.2);
        let grain_samps = (grain_ms * 0.001 * self.sr).clamp(256.0, 24_000.0);
        let grain_inc = 1.0 / grain_samps;
        let base_rate = 2.0_f32.powf(pitch_st / 12.0);
        let damp_fc = 13_000.0 * (1200.0 / 13_000.0_f32).powf(hf_damp);
        let damp_a = lp_coeff_hz(damp_fc, self.sr);
        let fb_gain = if freeze { 0.992 } else { 0.38 + 0.58 * decay_param };
        let mod_samps_max = (0.35 + 1.85 * mod_depth) * 0.001 * self.sr;
        let lfo_inc = mod_rate / self.sr;

        for i in 0..frames {
            let dry_l = l[i];
            let dry_r = r[i];

            let mix = self.mix_smooth.next();
            let pre_ms = self.pre_smooth.next();
            let pre_samps = (pre_ms * 0.001 * self.sr).clamp(2.0, (TZ_PREDELAY_LEN - 8) as f32);

            // 1. Pre-delay
            let pd_l = read_hermite_pow2(&self.pre_l, self.pre_idx, pre_samps, TZ_PREDELAY_MASK);
            let pd_r = read_hermite_pow2(&self.pre_r, self.pre_idx, pre_samps, TZ_PREDELAY_MASK);
            self.pre_l[self.pre_idx] = dry_l;
            self.pre_r[self.pre_idx] = dry_r;
            self.pre_idx = (self.pre_idx + 1) & TZ_PREDELAY_MASK;

            // 2. Capture into granular ring buffer (unless frozen with existing audio)
            if !freeze {
                self.grain_l[self.grain_write] = pd_l;
                self.grain_r[self.grain_write] = pd_r;
                self.grain_write = (self.grain_write + 1) & TZ_GRAIN_BUF_MASK;
            } else {
                // In freeze mode, gently seed buffer if completely silent so freeze on fresh audio still captures
                let energy = self.grain_l[self.grain_write].abs() + self.grain_r[self.grain_write].abs();
                if energy < 1e-5 {
                    self.grain_l[self.grain_write] = pd_l;
                    self.grain_r[self.grain_write] = pd_r;
                    self.grain_write = (self.grain_write + 1) & TZ_GRAIN_BUF_MASK;
                }
            }

            // 3. Evaluate 4 overlapping Hann-windowed micro-grains
            let mut gr_l = 0.0_f32;
            let mut gr_r = 0.0_f32;
            for g_idx in 0..4 {
                if self.grains[g_idx].phase >= 1.0 {
                    self.respawn_grain(g_idx, grain_samps, base_rate, rev_mix, time_warp, stereo_warp);
                }
                let g = &mut self.grains[g_idx];
                let win = 0.5 * (1.0 - (g.phase * TAU).cos());
                let sl = Self::read_grain_linear(&self.grain_l, g.read_pos);
                let sr_s = Self::read_grain_linear(&self.grain_r, g.read_pos);
                let mono_g = 0.5 * (sl + sr_s);
                gr_l += (sl * 0.55 + mono_g * (1.0 - g.pan)) * win * 0.55;
                gr_r += (sr_s * 0.55 + mono_g * g.pan) * win * 0.55;

                let step = if g.reverse { -g.rate } else { g.rate };
                g.read_pos += step;
                g.phase += grain_inc;
            }

            // Blend direct pre-delayed signal with time-warped grains to feed the 8-ch tank
            let in_l = if freeze { gr_l * 0.15 } else { pd_l * (1.0 - grain_mix * 0.65) + gr_l * grain_mix };
            let in_r = if freeze { gr_r * 0.15 } else { pd_r * (1.0 - grain_mix * 0.65) + gr_r * grain_mix };

            // 4. 8-Channel Modulated Hadamard Diffusion Tank
            let mut rd = [0.0_f32; TZ_FDN_CH];
            for ch in 0..TZ_FDN_CH {
                self.fdn_lfo_phase[ch] += lfo_inc * (0.85 + 0.06 * ch as f32);
                if self.fdn_lfo_phase[ch] >= 1.0 {
                    self.fdn_lfo_phase[ch] -= 1.0;
                }
                let lfo = (self.fdn_lfo_phase[ch] * TAU).sin();
                let delay = (TZ_BASE_DELAYS_48K[ch] * sr_scale + lfo * mod_samps_max)
                    .clamp(32.0, (TZ_FDN_LINE_LEN - 8) as f32);
                let base_off = ch * TZ_FDN_LINE_LEN;
                let line = &self.fdn_buf[base_off..base_off + TZ_FDN_LINE_LEN];
                let raw = read_hermite_pow2(line, self.fdn_idx[ch], delay, TZ_FDN_LINE_MASK);
                // Per-channel HF absorption
                self.fdn_lp[ch] = (1.0 - damp_a) * raw + damp_a * self.fdn_lp[ch];
                rd[ch] = self.fdn_lp[ch];
            }

            // Orthonormal 8x8 Walsh-Hadamard transform (zero allocations, exact energy preservation)
            let a0 = rd[0] + rd[1];
            let a1 = rd[0] - rd[1];
            let a2 = rd[2] + rd[3];
            let a3 = rd[2] - rd[3];
            let a4 = rd[4] + rd[5];
            let a5 = rd[4] - rd[5];
            let a6 = rd[6] + rd[7];
            let a7 = rd[6] - rd[7];

            let b0 = a0 + a2;
            let b1 = a1 + a3;
            let b2 = a0 - a2;
            let b3 = a1 - a3;
            let b4 = a4 + a6;
            let b5 = a5 + a7;
            let b6 = a4 - a6;
            let b7 = a5 - a7;

            let mixed = [
                (b0 + b4) * TZ_HADAMARD_NORM,
                (b1 + b5) * TZ_HADAMARD_NORM,
                (b2 + b6) * TZ_HADAMARD_NORM,
                (b3 + b7) * TZ_HADAMARD_NORM,
                (b0 - b4) * TZ_HADAMARD_NORM,
                (b1 - b5) * TZ_HADAMARD_NORM,
                (b2 - b6) * TZ_HADAMARD_NORM,
                (b3 - b7) * TZ_HADAMARD_NORM,
            ];

            for ch in 0..TZ_FDN_CH {
                let inj = if (ch & 1) == 0 { in_l } else { in_r };
                let sign = if (ch & 2) == 0 { 1.0 } else { -1.0 };
                let next_val = self.fdn_sat[ch].process(mixed[ch] * fb_gain + inj * 0.30 * sign);
                let base_off = ch * TZ_FDN_LINE_LEN;
                let w = self.fdn_idx[ch];
                self.fdn_buf[base_off + w] = next_val;
                self.fdn_idx[ch] = (w + 1) & TZ_FDN_LINE_MASK;
            }

            let tank_l = (rd[0] + rd[2] - rd[4] + rd[6]) * 0.42 + gr_l * grain_mix * 0.35;
            let tank_r = (rd[1] - rd[3] + rd[5] + rd[7]) * 0.42 + gr_r * grain_mix * 0.35;

            // Mid/Side Stereo Warp + Low-Cut + DC block
            let mid = 0.5 * (tank_l + tank_r);
            let side = 0.5 * (tank_l - tank_r) * (0.4 + 1.15 * stereo_warp);
            let wet_l = self.dc_l.process(self.hp_l.process(mid + side, low_cut, 0.707, SvfMode::Hp12, self.sr));
            let wet_r = self.dc_r.process(self.hp_r.process(mid - side, low_cut, 0.707, SvfMode::Hp12, self.sr));

            l[i] = soft_limit(dry_l * (1.0 - mix) + wet_l * mix);
            r[i] = soft_limit(dry_r * (1.0 - mix) + wet_r * mix);
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::{vec};
    use super::*;

    const FORBIDDEN_TRADEMARKS: [&str; 11] = [
        "moog",
        "dfam",
        "behringer",
        "edge",
        "wem",
        "copicat",
        "output",
        "portal",
        "cableguys",
        "shaperbox",
        "swtd",
    ];

    fn assert_no_trademarks(label: &str, text: &str) {
        let lower = text.to_ascii_lowercase();
        for &bad in &FORBIDDEN_TRADEMARKS {
            assert!(
                !lower.contains(bad),
                "Forbidden trademark '{}' found in {} ('{}')",
                bad,
                label,
                text
            );
        }
    }

    fn verify_instrument_contract<I: SympInstrument>(
        mut make: impl FnMut(f32) -> I,
        expected_id: &str,
        expected_presets: usize,
        min_params: usize,
    ) {
        let mut inst = make(48_000.0);
        assert_eq!(inst.instrument_id(), expected_id);
        assert_no_trademarks("instrument_id", inst.instrument_id());
        assert_no_trademarks("display_name", inst.display_name());
        assert_no_trademarks("category", inst.category());

        let specs = inst.param_specs();
        assert!(specs.len() >= min_params, "Expected >= {} params, got {}", min_params, specs.len());
        for spec in specs {
            assert_no_trademarks("param.name", spec.name);
            assert_no_trademarks("param.group", spec.group);
            // Round-trip min, mid, max, and default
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
            let n = (sr * 0.25) as usize;
            let mut out_l = vec![0.0_f32; n];
            let mut out_r = vec![0.0_f32; n];
            let events = [
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 36, velocity: 0.95 } },
                SympEvent { sample_offset: (n / 4) as u32, kind: SympEventKind::NoteOn { note: 38, velocity: 0.90 } },
                SympEvent { sample_offset: (n / 2) as u32, kind: SympEventKind::NoteOn { note: 42, velocity: 0.85 } },
                SympEvent { sample_offset: (3 * n / 4) as u32, kind: SympEventKind::NoteOn { note: 49, velocity: 0.90 } },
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
                    assert!(out_l[i].is_finite() && out_r[i].is_finite(), "Non-finite output in {} preset {} @ {} Hz", expected_id, meta.name, sr);
                    peak = peak.max(out_l[i].abs()).max(out_r[i].abs());
                    energy += out_l[i] * out_l[i] + out_r[i] * out_r[i];
                }
                assert!(peak <= 1.0 + 1e-6, "Peak {} > 1.0 in {} preset {} @ {} Hz", peak, expected_id, meta.name, sr);
                let rms = (energy / (2 * n) as f32).sqrt();
                assert!(rms > 1e-3, "Silent audio (rms={}) in {} preset {} @ {} Hz", rms, expected_id, meta.name, sr);
            }
        }

        // Bit-determinism across reset()
        let mut det = make(48_000.0);
        det.load_preset(0);
        let events = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 36, velocity: 0.92 } },
            SympEvent { sample_offset: 2048, kind: SympEventKind::NoteOn { note: 40, velocity: 0.85 } },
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
        expected_presets: usize,
        min_params: usize,
    ) {
        let mut fx = make(48_000.0);
        assert_eq!(fx.effect_id(), expected_id);
        assert_no_trademarks("effect_id", fx.effect_id());
        assert_no_trademarks("display_name", fx.display_name());
        assert_no_trademarks("category", fx.category());

        let specs = fx.param_specs();
        assert!(specs.len() >= min_params, "Expected >= {} params, got {}", min_params, specs.len());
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
                // Generate rich stereo percussive-chord test signal
                for i in 0..n {
                    let t = i as f32 / sr;
                    let env = if t < 0.20 { (-t * 6.0).exp() } else { 0.0 };
                    l[i] = 0.45 * env * ((TAU * 220.0 * t).sin() + 0.5 * (TAU * 330.0 * t).sin());
                    r[i] = 0.45 * env * ((TAU * 220.5 * t).sin() + 0.5 * (TAU * 440.0 * t).sin());
                }
                eng.process_stereo(&mut l, &mut r);

                let mut peak = 0.0_f32;
                let mut energy = 0.0_f32;
                for i in 0..n {
                    assert!(l[i].is_finite() && r[i].is_finite(), "Non-finite output in {} preset {} @ {} Hz", expected_id, meta.name, sr);
                    peak = peak.max(l[i].abs()).max(r[i].abs());
                    energy += l[i] * l[i] + r[i] * r[i];
                }
                assert!(peak <= 1.0 + 1e-6, "Peak {} > 1.0 in {} preset {} @ {} Hz", peak, expected_id, meta.name, sr);
                let rms = (energy / (2 * n) as f32).sqrt();
                assert!(rms > 1e-3, "Silent audio (rms={}) in {} preset {} @ {} Hz", rms, expected_id, meta.name, sr);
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
    fn test_steam_perc_full_contract() {
        verify_instrument_contract(SympSteamPercEngine::new, "org.symp.steam_perc", 12, 16);
    }

    #[test]
    fn test_chaos_drums_full_contract() {
        verify_instrument_contract(SympChaosDrumsEngine::new, "org.symp.chaos_drums", 10, 14);
    }

    #[test]
    fn test_tapecat_full_contract() {
        verify_effect_contract(SympTapeCat::new, "org.symp.fx.tapecat", 10, 14);
    }

    #[test]
    fn test_pump_full_contract() {
        verify_effect_contract(SympPump::new, "org.symp.fx.pump", 10, 12);
    }

    #[test]
    fn test_timezone_full_contract() {
        verify_effect_contract(SympTimeZone::new, "org.symp.fx.timezone", 10, 14);
    }

    #[test]
    fn test_total_52_presets_and_self_oscillation_stability() {
        let total = SympSteamPercEngine::new(48_000.0).preset_count()
            + SympChaosDrumsEngine::new(48_000.0).preset_count()
            + SympTapeCat::new(48_000.0).preset_count()
            + SympPump::new(48_000.0).preset_count()
            + SympTimeZone::new(48_000.0).preset_count();
        assert_eq!(total, 52);

        // Stress-test TapeCat self-oscillation (Feedback = 1.15) for 2 seconds
        let mut tape = SympTapeCat::new(48_000.0);
        tape.load_preset(2); // Dub Siren Self-Oscillation
        tape.set_param(tapecat_param::FEEDBACK, 1.15);
        let mut l = vec![0.0_f32; 96_000];
        let mut r = vec![0.0_f32; 96_000];
        l[0] = 0.9;
        r[0] = 0.9;
        tape.process_stereo(&mut l, &mut r);
        for i in 0..l.len() {
            assert!(l[i].is_finite() && r[i].is_finite());
            assert!(l[i].abs() <= 1.0 && r[i].abs() <= 1.0);
        }
        // Tail at 1.5s should still be audibly self-oscillating!
        let tail_rms = (l[72_000..96_000].iter().map(|x| x * x).sum::<f32>() / 24_000.0).sqrt();
        assert!(tail_rms > 0.01, "Expected self-oscillating tail, got rms={}", tail_rms);
    }
}
