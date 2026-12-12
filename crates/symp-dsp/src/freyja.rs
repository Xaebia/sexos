//! SYMP Freyja — Clean-Room Pure-Rust 16-Voice Semi-Modular Synthesizer.
//!
//! Zero external dependencies, zero heap allocations on the audio thread, bit-deterministic,
//! and sample-rate invariant across 44.1 / 48 / 96 / 192 kHz.
//!
//! Architecture:
//! - 3 independent oscillators per voice (`Analog`, `Wavetable`, `Multi`, `Vector`,
//!   `Chiptune`, `Fm`, `Pm`, `Noise`) with per-osc routing to Filter 1 / Filter 2
//! - 2 dual-routing filters per voice (parallel or serial Filter 1 -> Filter 2):
//!   `Bypass`, `Ladder24`, `Ladder12`, `SvkLowpass`, `SvkBandpass`, `SvkHighpass`,
//!   `DiodeLadder`, `Formant`, `Comb`, `RingMod`
//! - 4 sample-rate-invariant ADSR envelopes + 4 multi-wave LFOs + XY pad
//! - 9-slot modulation matrix
//! - Built-in zero-allocation Arpeggiator (Up, Down, UpDown, Random)
//! - 5-stage stereo FX bus: ADAA1 Distortion -> 4-Stage Phaser -> Flanger/Chorus ->
//!   Stereo Ping-Pong Delay -> Dattorro Plate Reverb -> Master Limiter (`peak <= 1.0`)
//! - Native `.odin` JUCE binary ValueTree importer (`parse_odin_patch_bytes`)

use alloc::{boxed::Box};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument, TuningTable};

use crate::freyja_presets::{FREYJA_FACTORY_PRESETS, FREYJA_FACTORY_PRESET_COUNT};
use crate::primitives::{Adaa1Tanh, CytomicSvf, PlateReverb, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::simd_core::{F32x4, SimdCytomicSvf4, VoiceSleepGate};
use crate::smoother::Smoother;

pub const FREYJA_MAX_VOICES: usize = 16;
const COMB_BUF_LEN: usize = 1024;
const COMB_BUF_MASK: usize = COMB_BUF_LEN - 1;
const MOD_DELAY_LEN: usize = 2048;
const MOD_DELAY_MASK: usize = MOD_DELAY_LEN - 1;
const STEREO_DELAY_LEN: usize = 16384;
const STEREO_DELAY_MASK: usize = STEREO_DELAY_LEN - 1;

// ---------------------------------------------------------------------------
// Public enums & preset data model
// ---------------------------------------------------------------------------

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreyjaOscMode {
    Analog = 0,
    Wavetable = 1,
    Multi = 2,
    Vector = 3,
    Chiptune = 4,
    Fm = 5,
    Pm = 6,
    Noise = 7,
}

impl FreyjaOscMode {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Analog,
            1 => Self::Wavetable,
            2 => Self::Multi,
            3 => Self::Vector,
            4 => Self::Chiptune,
            5 => Self::Fm,
            6 => Self::Pm,
            _ => Self::Noise,
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreyjaFilterMode {
    Bypass = 0,
    Ladder24 = 1,
    Ladder12 = 2,
    SvkLowpass = 3,
    SvkBandpass = 4,
    SvkHighpass = 5,
    DiodeLadder = 6,
    Formant = 7,
    Comb = 8,
    RingMod = 9,
}

impl FreyjaFilterMode {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Bypass,
            1 => Self::Ladder24,
            2 => Self::Ladder12,
            3 => Self::SvkLowpass,
            4 => Self::SvkBandpass,
            5 => Self::SvkHighpass,
            6 => Self::DiodeLadder,
            7 => Self::Formant,
            8 => Self::Comb,
            _ => Self::RingMod,
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreyjaModSource {
    None = 0,
    Env1 = 1,
    Env2 = 2,
    Env3 = 3,
    Env4 = 4,
    Lfo1 = 5,
    Lfo2 = 6,
    Lfo3 = 7,
    Lfo4 = 8,
    Velocity = 9,
    ModWheel = 10,
    XyX = 11,
    XyY = 12,
    Pitch = 13,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreyjaModDest {
    None = 0,
    Osc1Pitch = 1,
    Osc2Pitch = 2,
    Osc3Pitch = 3,
    Osc1Pos = 4,
    Osc2Pos = 5,
    Osc3Pos = 6,
    Osc1Vol = 7,
    Osc2Vol = 8,
    Osc3Vol = 9,
    Fil1Cutoff = 10,
    Fil1Reso = 11,
    Fil2Cutoff = 12,
    Fil2Reso = 13,
    Amp = 14,
    Pan = 15,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreyjaModSlot {
    pub src: FreyjaModSource,
    pub dst: FreyjaModDest,
    pub amount: f32,
}

impl FreyjaModSlot {
    pub const EMPTY: Self = Self {
        src: FreyjaModSource::None,
        dst: FreyjaModDest::None,
        amount: 0.0,
    };
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreyjaOscSpec {
    pub mode: FreyjaOscMode,
    pub wave: u8,
    pub oct: i8,
    pub semi: i8,
    pub fine: f32,
    pub vol: f32,
    pub pw: f32,
    pub position: f32,
    pub drift: f32,
    pub fm_exp: bool,
    pub carrier_ratio: f32,
    pub mod_ratio: f32,
    pub fm_amount: f32,
    pub to_fil1: bool,
    pub to_fil2: bool,
}

impl FreyjaOscSpec {
    pub const fn default_active() -> Self {
        Self {
            mode: FreyjaOscMode::Analog,
            wave: 0,
            oct: 0,
            semi: 0,
            fine: 0.0,
            vol: 0.85,
            pw: 0.5,
            position: 0.0,
            drift: 0.08,
            fm_exp: false,
            carrier_ratio: 1.0,
            mod_ratio: 1.0,
            fm_amount: 0.0,
            to_fil1: true,
            to_fil2: false,
        }
    }

    pub const fn default_muted() -> Self {
        Self {
            vol: 0.0,
            to_fil1: false,
            ..Self::default_active()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreyjaFilterSpec {
    pub mode: FreyjaFilterMode,
    pub cutoff_hz: f32,
    pub reso: f32,
    pub saturation: f32,
    pub env_amount: f32,
    pub kbd_follow: f32,
    pub vowel_pos: f32,
}

impl FreyjaFilterSpec {
    pub const fn default_lp() -> Self {
        Self {
            mode: FreyjaFilterMode::Ladder24,
            cutoff_hz: 6500.0,
            reso: 0.15,
            saturation: 0.1,
            env_amount: 0.25,
            kbd_follow: 0.25,
            vowel_pos: 0.0,
        }
    }

    pub const fn default_bypass() -> Self {
        Self {
            mode: FreyjaFilterMode::Bypass,
            cutoff_hz: 12000.0,
            reso: 0.1,
            saturation: 0.0,
            env_amount: 0.0,
            kbd_follow: 0.0,
            vowel_pos: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreyjaEnvSpec {
    pub attack_s: f32,
    pub decay_s: f32,
    pub sustain: f32,
    pub release_s: f32,
}

impl FreyjaEnvSpec {
    pub const fn new(attack_s: f32, decay_s: f32, sustain: f32, release_s: f32) -> Self {
        Self {
            attack_s,
            decay_s,
            sustain,
            release_s,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreyjaLfoSpec {
    pub freq_hz: f32,
    pub wave: u8,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreyjaPreset {
    pub name: &'static str,
    pub category: &'static str,
    pub author: &'static str,
    pub oscs: [FreyjaOscSpec; 3],
    pub fil1: FreyjaFilterSpec,
    pub fil2: FreyjaFilterSpec,
    pub fil1_to_fil2: bool,
    pub fil1_to_amp: bool,
    pub fil2_to_amp: bool,
    pub envs: [FreyjaEnvSpec; 4],
    pub lfos: [FreyjaLfoSpec; 4],
    pub mod_matrix: [FreyjaModSlot; 9],
    pub xy_x: f32,
    pub xy_y: f32,
    pub unison: u8,
    pub unison_detune: f32,
    pub unison_width: f32,
    pub glide: f32,
    pub amp_gain: f32,
    pub amp_pan: f32,
    pub dist_on: bool,
    pub dist_boost: f32,
    pub dist_mix: f32,
    pub phaser_on: bool,
    pub phaser_rate: f32,
    pub phaser_depth: f32,
    pub phaser_feedback: f32,
    pub phaser_mix: f32,
    pub flanger_on: bool,
    pub flanger_rate: f32,
    pub flanger_depth: f32,
    pub flanger_feedback: f32,
    pub flanger_mix: f32,
    pub chorus_on: bool,
    pub chorus_rate: f32,
    pub chorus_depth: f32,
    pub chorus_feedback: f32,
    pub chorus_mix: f32,
    pub delay_on: bool,
    pub delay_time_s: f32,
    pub delay_feedback: f32,
    pub delay_mix: f32,
    pub delay_pingpong: bool,
    pub reverb_on: bool,
    pub reverb_size: f32,
    pub reverb_damp: f32,
    pub reverb_mix: f32,
    pub arp_on: bool,
    pub arp_mode: u8,
    pub arp_rate_hz: f32,
    pub arp_octaves: u8,
}

impl FreyjaPreset {
    pub const fn init() -> Self {
        Self {
            name: "Freyja Init",
            category: "Init",
            author: "SYMP Factory",
            oscs: [
                FreyjaOscSpec::default_active(),
                FreyjaOscSpec::default_muted(),
                FreyjaOscSpec::default_muted(),
            ],
            fil1: FreyjaFilterSpec::default_lp(),
            fil2: FreyjaFilterSpec::default_bypass(),
            fil1_to_fil2: false,
            fil1_to_amp: true,
            fil2_to_amp: false,
            envs: [
                FreyjaEnvSpec::new(0.005, 0.25, 0.75, 0.25),
                FreyjaEnvSpec::new(0.005, 0.35, 0.4, 0.25),
                FreyjaEnvSpec::new(0.01, 0.4, 0.5, 0.3),
                FreyjaEnvSpec::new(0.01, 0.5, 0.5, 0.3),
            ],
            lfos: [
                FreyjaLfoSpec { freq_hz: 2.0, wave: 0 },
                FreyjaLfoSpec { freq_hz: 4.0, wave: 0 },
                FreyjaLfoSpec { freq_hz: 1.0, wave: 2 },
                FreyjaLfoSpec { freq_hz: 0.5, wave: 0 },
            ],
            mod_matrix: [FreyjaModSlot::EMPTY; 9],
            xy_x: 0.5,
            xy_y: 0.5,
            unison: 1,
            unison_detune: 0.15,
            unison_width: 0.5,
            glide: 0.0,
            amp_gain: 0.9,
            amp_pan: 0.0,
            dist_on: false,
            dist_boost: 0.3,
            dist_mix: 0.0,
            phaser_on: false,
            phaser_rate: 0.4,
            phaser_depth: 0.3,
            phaser_feedback: 0.25,
            phaser_mix: 0.0,
            flanger_on: false,
            flanger_rate: 0.3,
            flanger_depth: 0.3,
            flanger_feedback: 0.3,
            flanger_mix: 0.0,
            chorus_on: false,
            chorus_rate: 0.4,
            chorus_depth: 0.35,
            chorus_feedback: 0.2,
            chorus_mix: 0.0,
            delay_on: false,
            delay_time_s: 0.28,
            delay_feedback: 0.35,
            delay_mix: 0.0,
            delay_pingpong: true,
            reverb_on: false,
            reverb_size: 0.45,
            reverb_damp: 0.4,
            reverb_mix: 0.0,
            arp_on: false,
            arp_mode: 0,
            arp_rate_hz: 8.0,
            arp_octaves: 1,
        }
    }
}

// ---------------------------------------------------------------------------
// Automatable VST/CLAP ParamSpec table (40 parameters)
// ---------------------------------------------------------------------------

pub const FREYJA_PARAM_SPECS: &[ParamSpec] = &[
    // Osc 1 (0..5)
    ParamSpec::new(0, "Osc 1 Mode", "Osc 1", 0.0, 7.0, 0.0, "", true),
    ParamSpec::new(1, "Osc 1 Wave", "Osc 1", 0.0, 7.0, 0.0, "", true),
    ParamSpec::new(2, "Osc 1 Oct", "Osc 1", -4.0, 4.0, 0.0, "oct", true),
    ParamSpec::new(3, "Osc 1 Semi", "Osc 1", -12.0, 12.0, 0.0, "st", true),
    ParamSpec::new(4, "Osc 1 Vol", "Osc 1", 0.0, 2.0, 0.85, "", false),
    ParamSpec::new(5, "Osc 1 Pos/PW", "Osc 1", 0.0, 1.0, 0.5, "", false),
    // Osc 2 (6..10)
    ParamSpec::new(6, "Osc 2 Mode", "Osc 2", 0.0, 7.0, 0.0, "", true),
    ParamSpec::new(7, "Osc 2 Oct", "Osc 2", -4.0, 4.0, 0.0, "oct", true),
    ParamSpec::new(8, "Osc 2 Semi", "Osc 2", -12.0, 12.0, 0.0, "st", true),
    ParamSpec::new(9, "Osc 2 Vol", "Osc 2", 0.0, 2.0, 0.0, "", false),
    ParamSpec::new(10, "Osc 2 Pos/PW", "Osc 2", 0.0, 1.0, 0.5, "", false),
    // Osc 3 (11..14)
    ParamSpec::new(11, "Osc 3 Mode", "Osc 3", 0.0, 7.0, 0.0, "", true),
    ParamSpec::new(12, "Osc 3 Oct", "Osc 3", -4.0, 4.0, 0.0, "oct", true),
    ParamSpec::new(13, "Osc 3 Vol", "Osc 3", 0.0, 2.0, 0.0, "", false),
    ParamSpec::new(14, "Osc 3 Pos/PW", "Osc 3", 0.0, 1.0, 0.5, "", false),
    // Filter 1 (15..20)
    ParamSpec::new(15, "Filter 1 Mode", "Filter 1", 0.0, 9.0, 1.0, "", true),
    ParamSpec::new(16, "Filter 1 Cutoff", "Filter 1", 20.0, 20000.0, 6500.0, "Hz", false),
    ParamSpec::new(17, "Filter 1 Reso", "Filter 1", 0.0, 0.96, 0.15, "", false),
    ParamSpec::new(18, "Filter 1 Drive", "Filter 1", 0.0, 1.0, 0.1, "", false),
    ParamSpec::new(19, "Filter 1 Env Amt", "Filter 1", -1.0, 1.0, 0.25, "", false),
    ParamSpec::new(20, "Filter 1 Kbd", "Filter 1", 0.0, 1.0, 0.25, "", false),
    // Filter 2 (21..24)
    ParamSpec::new(21, "Filter 2 Mode", "Filter 2", 0.0, 9.0, 0.0, "", true),
    ParamSpec::new(22, "Filter 2 Cutoff", "Filter 2", 20.0, 20000.0, 12000.0, "Hz", false),
    ParamSpec::new(23, "Filter 2 Reso", "Filter 2", 0.0, 0.96, 0.1, "", false),
    ParamSpec::new(24, "Filter Serial", "Filter 2", 0.0, 1.0, 0.0, "", true),
    // Envelopes (25..32)
    ParamSpec::new(25, "Amp Attack", "Amp Env", 0.001, 10.0, 0.005, "s", false),
    ParamSpec::new(26, "Amp Decay", "Amp Env", 0.001, 10.0, 0.25, "s", false),
    ParamSpec::new(27, "Amp Sustain", "Amp Env", 0.0, 1.0, 0.75, "", false),
    ParamSpec::new(28, "Amp Release", "Amp Env", 0.001, 10.0, 0.25, "s", false),
    ParamSpec::new(29, "Fil Attack", "Fil Env", 0.001, 10.0, 0.005, "s", false),
    ParamSpec::new(30, "Fil Decay", "Fil Env", 0.001, 10.0, 0.35, "s", false),
    ParamSpec::new(31, "Fil Sustain", "Fil Env", 0.0, 1.0, 0.4, "", false),
    ParamSpec::new(32, "Fil Release", "Fil Env", 0.001, 10.0, 0.25, "s", false),
    // LFO 1 & XY (33..36)
    ParamSpec::new(33, "LFO 1 Rate", "Mod", 0.05, 40.0, 2.0, "Hz", false),
    ParamSpec::new(34, "LFO 1 Wave", "Mod", 0.0, 4.0, 0.0, "", true),
    ParamSpec::new(35, "XY Pad X", "Mod", 0.0, 1.0, 0.5, "", false),
    ParamSpec::new(36, "XY Pad Y", "Mod", 0.0, 1.0, 0.5, "", false),
    // FX & Global (37..43)
    ParamSpec::new(37, "Dist Mix", "FX", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(38, "Chorus Mix", "FX", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(39, "Delay Mix", "FX", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(40, "Reverb Mix", "FX", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(41, "Unison", "Global", 1.0, 6.0, 1.0, "", true),
    ParamSpec::new(42, "Glide", "Global", 0.0, 1.0, 0.0, "", false),
    ParamSpec::new(43, "Master Gain", "Global", 0.0, 2.0, 0.9, "", false),
];

// ---------------------------------------------------------------------------
// Internal DSP building blocks
// ---------------------------------------------------------------------------

#[inline]
fn poly_blep(t: f32, dt: f32) -> f32 {
    if dt <= 1e-7 {
        return 0.0;
    }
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
fn fast_tanh(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    x.clamp(-12.0, 12.0).tanh()
}

#[derive(Clone, Copy)]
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

    fn trigger(&mut self) {
        self.stage = 1;
    }

    fn release(&mut self) {
        if self.stage != 0 {
            self.stage = 4;
        }
    }

    #[inline]
    fn is_active(&self) -> bool {
        self.stage != 0
    }

    #[inline]
    fn next(&mut self, spec: &FreyjaEnvSpec, sr: f32) -> f32 {
        match self.stage {
            0 => 0.0,
            1 => {
                // Concave analog RC attack (target = 1.25 asymptotic curve for snappy transients)
                let tau = (spec.attack_s.max(0.001) * sr).max(1.0);
                let coeff = 1.0 - (-1.61 / tau).exp();
                self.level += coeff * (1.25 - self.level);
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = 2;
                }
                self.level
            }
            2 => {
                let tau = (spec.decay_s.max(0.001) * sr).max(1.0);
                let coeff = 1.0 - (-3.2 / tau).exp();
                let sus = spec.sustain.clamp(0.0, 1.0);
                self.level += coeff * (sus - self.level);
                if (self.level - sus).abs() < 1e-4 {
                    self.level = sus;
                    self.stage = 3;
                }
                self.level
            }
            3 => {
                let sus = spec.sustain.clamp(0.0, 1.0);
                self.level += 0.002 * (sus - self.level);
                self.level
            }
            _ => {
                let tau = (spec.release_s.max(0.001) * sr).max(1.0);
                let coeff = 1.0 - (-3.5 / tau).exp();
                self.level += coeff * (0.0 - self.level);
                if self.level < 1e-4 {
                    self.level = 0.0;
                    self.stage = 0;
                }
                self.level
            }
        }
    }
}

#[derive(Clone, Copy)]
struct LfoState {
    phase: f32,
    sh_val: f32,
}

impl LfoState {
    const fn new() -> Self {
        Self {
            phase: 0.0,
            sh_val: 0.0,
        }
    }

    fn reset(&mut self) {
        self.phase = 0.0;
        self.sh_val = 0.0;
    }

    #[inline]
    fn next(&mut self, spec: &FreyjaLfoSpec, sr: f32, rng: &mut DetRng) -> f32 {
        let dt = (spec.freq_hz.clamp(0.05, 40.0) / sr).clamp(1e-7, 0.45);
        self.phase += dt;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
            self.sh_val = rng.next_bipolar();
        }
        let p = self.phase;
        match spec.wave {
            0 => (p * TAU).sin(),
            1 => 2.0 * p - 1.0,
            2 => 1.0 - 4.0 * (p - 0.5).abs(),
            3 => {
                if p < 0.5 {
                    1.0
                } else {
                    -1.0
                }
            }
            _ => self.sh_val,
        }
    }
}

#[derive(Clone, Copy)]
struct OscState {
    phase: f32,
    phase_b: f32,
    phase_c: f32,
    mod_phase: f32,
    drift_val: f32,
    pink_b0: f32,
    pink_b1: f32,
    pink_b2: f32,
}

impl OscState {
    const fn new() -> Self {
        Self {
            phase: 0.0,
            phase_b: 0.33,
            phase_c: 0.67,
            mod_phase: 0.0,
            drift_val: 0.0,
            pink_b0: 0.0,
            pink_b1: 0.0,
            pink_b2: 0.0,
        }
    }

    fn reset(&mut self, seed_offset: f32) {
        self.phase = seed_offset.fract();
        self.phase_b = (seed_offset + 0.31).fract();
        self.phase_c = (seed_offset + 0.67).fract();
        self.mod_phase = 0.0;
        self.drift_val = 0.0;
        self.pink_b0 = 0.0;
        self.pink_b1 = 0.0;
        self.pink_b2 = 0.0;
    }

    #[inline]
    fn step_saw(phase: &mut f32, dt: f32) -> f32 {
        let mut y = 2.0 * *phase - 1.0;
        y -= poly_blep(*phase, dt);
        *phase += dt;
        if *phase >= 1.0 {
            *phase -= 1.0;
        }
        y
    }

    #[inline]
    fn next(
        &mut self,
        spec: &FreyjaOscSpec,
        base_hz: f32,
        pitch_mod_st: f32,
        pos_mod: f32,
        xy_x: f32,
        xy_y: f32,
        sr: f32,
        rng: &mut DetRng,
    ) -> f32 {
        // Analog drift: gentle low-pass filtered random walk in semitones
        if spec.drift > 0.001 {
            let drift_coeff = (15.0 / sr).clamp(1e-5, 0.01);
            self.drift_val += drift_coeff * (rng.next_bipolar() - self.drift_val);
        } else {
            self.drift_val = 0.0;
        }
        let drift_st = self.drift_val * spec.drift * 0.25;
        let total_st =
            spec.oct as f32 * 12.0 + spec.semi as f32 + spec.fine * 0.01 + pitch_mod_st + drift_st;
        let freq_hz = (base_hz * 2.0_f32.powf(total_st / 12.0)).clamp(10.0, sr * 0.45);
        let dt = (freq_hz / sr).clamp(1e-6, 0.45);
        let pos = (spec.position + pos_mod).clamp(0.0, 1.0);

        match spec.mode {
            FreyjaOscMode::Analog => {
                let p = self.phase;
                let y = match spec.wave % 4 {
                    0 => {
                        // PolyBLEP Saw
                        let mut s = 2.0 * p - 1.0;
                        s -= poly_blep(p, dt);
                        s
                    }
                    1 => {
                        // PolyBLEP Pulse with PWM
                        let pw = (spec.pw + pos_mod * 0.35).clamp(0.05, 0.95);
                        let mut s = if p < pw { 1.0 } else { -1.0 };
                        s += poly_blep(p, dt);
                        let p2 = (p - pw).rem_euclid(1.0);
                        s -= poly_blep(p2, dt);
                        s
                    }
                    2 => {
                        // Triangle
                        1.0 - 4.0 * (p - 0.5).abs()
                    }
                    _ => (p * TAU).sin(),
                };
                self.phase += dt;
                if self.phase >= 1.0 {
                    self.phase -= 1.0;
                }
                y
            }
            FreyjaOscMode::Wavetable => {
                // Band-limited harmonic morphing (up to 6 harmonics, attenuated near Nyquist)
                let theta = self.phase * TAU;
                let mut y = 0.0;
                let mut norm = 0.0;
                let bank_tilt = 0.4 + 0.12 * (spec.wave % 8) as f32;
                let max_h = ((sr * 0.44) / freq_hz.max(20.0)).min(8.0) as usize;
                let h_count = max_h.max(1);
                for h in 1..=h_count {
                    let hf = h as f32;
                    let morph = ((hf - 1.0) * 0.35 + pos * 2.5 + bank_tilt).cos().abs();
                    let amp = (0.35 + 0.65 * morph) / hf.powf(0.85 - 0.35 * pos);
                    y += amp * (theta * hf).sin();
                    norm += amp;
                }
                self.phase += dt;
                if self.phase >= 1.0 {
                    self.phase -= 1.0;
                }
                if norm > 1e-5 { y / norm } else { 0.0 }
            }
            FreyjaOscMode::Multi => {
                // 3-voice detuned supersaw stack
                let spread = 0.002 + pos * 0.025;
                let s0 = Self::step_saw(&mut self.phase, dt);
                let s1 = Self::step_saw(&mut self.phase_b, (dt * (1.0 + spread)).min(0.45));
                let s2 = Self::step_saw(&mut self.phase_c, (dt * (1.0 - spread)).max(1e-6));
                (s0 + s1 + s2) * 0.42
            }
            FreyjaOscMode::Vector => {
                // 4-corner XY-morphed oscillator
                let p = self.phase;
                let c_a = (p * TAU).sin();
                let c_b = (2.0 * p - 1.0) - poly_blep(p, dt);
                let c_c = if p < 0.5 { 1.0 } else { -1.0 } + poly_blep(p, dt)
                    - poly_blep((p + 0.5) % 1.0, dt);
                let c_d = 1.0 - 4.0 * (p - 0.5).abs();
                let vx = (xy_x * 0.7 + pos * 0.3).clamp(0.0, 1.0);
                let vy = xy_y.clamp(0.0, 1.0);
                let top = c_a + vx * (c_b - c_a);
                let bot = c_c + vx * (c_d - c_c);
                self.phase += dt;
                if self.phase >= 1.0 {
                    self.phase -= 1.0;
                }
                top + vy * (bot - top)
            }
            FreyjaOscMode::Chiptune => {
                // Duty-stepped chiptune pulse + optional lo-fi stepped wave
                let p = self.phase;
                let duty = match spec.wave % 4 {
                    0 => 0.125,
                    1 => 0.25,
                    2 => 0.5,
                    _ => 0.75,
                };
                let mut y = if p < duty { 1.0 } else { -1.0 };
                y += poly_blep(p, dt);
                let p2 = (p - duty).rem_euclid(1.0);
                y -= poly_blep(p2, dt);
                self.phase += dt;
                if self.phase >= 1.0 {
                    self.phase -= 1.0;
                }
                y * 0.85
            }
            FreyjaOscMode::Fm => {
                // 2-op exponential or linear FM
                let mod_dt = (dt * spec.mod_ratio.clamp(0.5, 16.0)).clamp(1e-6, 0.45);
                let m = (self.mod_phase * TAU).sin();
                self.mod_phase += mod_dt;
                if self.mod_phase >= 1.0 {
                    self.mod_phase -= 1.0;
                }
                let fm_depth = (spec.fm_amount + pos_mod * 0.5).clamp(0.0, 1.5);
                let car_dt = if spec.fm_exp {
                    dt * spec.carrier_ratio.clamp(0.5, 16.0) * 2.0_f32.powf(m * fm_depth * 2.0)
                } else {
                    dt * spec.carrier_ratio.clamp(0.5, 16.0) * (1.0 + m * fm_depth * 3.0)
                }
                .clamp(1e-6, 0.45);
                let y = (self.phase * TAU).sin();
                self.phase += car_dt;
                if self.phase >= 1.0 {
                    self.phase -= 1.0;
                }
                y
            }
            FreyjaOscMode::Pm => {
                // 2-op Phase Modulation
                let mod_dt = (dt * spec.mod_ratio.clamp(0.5, 16.0)).clamp(1e-6, 0.45);
                let car_dt = (dt * spec.carrier_ratio.clamp(0.5, 16.0)).clamp(1e-6, 0.45);
                let m = (self.mod_phase * TAU).sin();
                let pm_idx = (spec.fm_amount + pos * 0.5).clamp(0.0, 1.5) * 4.0;
                let y = (self.phase * TAU + m * pm_idx).sin();
                self.phase += car_dt;
                if self.phase >= 1.0 {
                    self.phase -= 1.0;
                }
                self.mod_phase += mod_dt;
                if self.mod_phase >= 1.0 {
                    self.mod_phase -= 1.0;
                }
                y
            }
            FreyjaOscMode::Noise => {
                let w = rng.next_bipolar();
                self.pink_b0 = 0.997 * self.pink_b0 + w * 0.0299;
                self.pink_b1 = 0.985 * self.pink_b1 + w * 0.0324;
                self.pink_b2 = 0.950 * self.pink_b2 + w * 0.0482;
                let pink = (self.pink_b0 + self.pink_b1 + self.pink_b2 + w * 0.18) * 1.4;
                w * (1.0 - pos) + pink * pos
            }
        }
    }
}

#[derive(Clone)]
struct VoiceFilter {
    ladder: [f32; 4],
    svf: CytomicSvf,
    formant_a: CytomicSvf,
    formant_b: CytomicSvf,
    formant_c: CytomicSvf,
    comb_buf: [f32; COMB_BUF_LEN],
    comb_idx: usize,
    comb_lp: f32,
    ring_phase: f32,
}

impl VoiceFilter {
    fn new() -> Self {
        Self {
            ladder: [0.0; 4],
            svf: CytomicSvf::new(),
            formant_a: CytomicSvf::new(),
            formant_b: CytomicSvf::new(),
            formant_c: CytomicSvf::new(),
            comb_buf: [0.0; COMB_BUF_LEN],
            comb_idx: 0,
            comb_lp: 0.0,
            ring_phase: 0.0,
        }
    }

    fn clear(&mut self) {
        self.ladder = [0.0; 4];
        self.svf.clear();
        self.formant_a.clear();
        self.formant_b.clear();
        self.formant_c.clear();
        self.comb_buf.fill(0.0);
        self.comb_idx = 0;
        self.comb_lp = 0.0;
        self.ring_phase = 0.0;
    }

    /// Unconditionally stable TPT trapezoidal 1-pole integrator (`cap_g = g / (1 + g)`).
    #[inline]
    fn tpt_stage(u: f32, s: &mut f32, cap_g: f32) -> f32 {
        let v = (u - *s) * cap_g;
        let y = v + *s;
        *s = y + v;
        y
    }

    #[inline]
    fn process(
        &mut self,
        x: f32,
        spec: &FreyjaFilterSpec,
        cutoff_hz: f32,
        reso: f32,
        sr: f32,
    ) -> f32 {
        let drive = 1.0 + spec.saturation.clamp(0.0, 1.0) * 3.0;
        let xin = if spec.saturation > 0.01 {
            fast_tanh(x * drive) / drive.sqrt()
        } else {
            x
        };
        let fc = cutoff_hz.clamp(25.0, sr * 0.43);
        let r = reso.clamp(0.0, 0.98);

        match spec.mode {
            FreyjaFilterMode::Bypass => xin,
            FreyjaFilterMode::Ladder24 => {
                // 4-pole ZDF/TPT ladder with algebraic zero-delay feedback & thermal saturation
                let g = (PI * fc / sr).tan().clamp(1e-4, 8.0);
                let cap_g = g / (1.0 + g);
                let one_m_g = 1.0 - cap_g;
                let g2 = cap_g * cap_g;
                let g3 = g2 * cap_g;
                let g4 = g2 * g2;
                let k = r * 3.92;
                let s_sum = one_m_g
                    * (g3 * self.ladder[0]
                        + g2 * self.ladder[1]
                        + cap_g * self.ladder[2]
                        + self.ladder[3]);
                let u = fast_tanh((xin - k * s_sum) / (1.0 + k * g4));
                let y0 = Self::tpt_stage(u, &mut self.ladder[0], cap_g);
                let y1 = Self::tpt_stage(y0, &mut self.ladder[1], cap_g);
                let y2 = Self::tpt_stage(y1, &mut self.ladder[2], cap_g);
                let y3 = Self::tpt_stage(y2, &mut self.ladder[3], cap_g);
                y3 * (1.0 + r * 0.65)
            }
            FreyjaFilterMode::Ladder12 => {
                // 2-pole ZDF/TPT ladder with algebraic zero-delay feedback & thermal saturation
                let g = (PI * fc / sr).tan().clamp(1e-4, 8.0);
                let cap_g = g / (1.0 + g);
                let one_m_g = 1.0 - cap_g;
                let g2 = cap_g * cap_g;
                let k = r * 3.5;
                let s_sum = one_m_g * (cap_g * self.ladder[0] + self.ladder[1]);
                let u = fast_tanh((xin - k * s_sum) / (1.0 + k * g2));
                let y0 = Self::tpt_stage(u, &mut self.ladder[0], cap_g);
                let y1 = Self::tpt_stage(y0, &mut self.ladder[1], cap_g);
                y1 * (1.0 + r * 0.5)
            }
            FreyjaFilterMode::DiodeLadder => {
                // Asymmetric diode-style 4-pole ZDF/TPT ladder with zero-DC-offset thermal drive
                const BIAS: f32 = 0.05;
                const BIAS_TANH: f32 = 0.049_958_374;
                let g = (PI * fc / sr).tan().clamp(1e-4, 8.0);
                let cap_g = g / (1.0 + g);
                let one_m_g = 1.0 - cap_g;
                let g2 = cap_g * cap_g;
                let g3 = g2 * cap_g;
                let g4 = g2 * g2;
                let k = r * 3.92;
                let s_sum = one_m_g
                    * (g3 * self.ladder[0]
                        + g2 * self.ladder[1]
                        + cap_g * self.ladder[2]
                        + self.ladder[3]);
                let u_lin = (xin - k * s_sum) / (1.0 + k * g4);
                let u = fast_tanh(u_lin * 1.25 + BIAS) - BIAS_TANH;
                let y0 = Self::tpt_stage(u, &mut self.ladder[0], cap_g);
                let y1 = Self::tpt_stage(fast_tanh(y0), &mut self.ladder[1], cap_g);
                let y2 = Self::tpt_stage(y1, &mut self.ladder[2], cap_g);
                let y3 = Self::tpt_stage(y2, &mut self.ladder[3], cap_g);
                y3 * (1.0 + r * 0.8)
            }
            FreyjaFilterMode::SvkLowpass => {
                let q = 0.707 + r * 10.0;
                self.svf.process(xin, fc, q, SvfMode::Lp12, sr)
            }
            FreyjaFilterMode::SvkBandpass => {
                let q = 0.707 + r * 12.0;
                self.svf.process(xin, fc, q, SvfMode::Bp12, sr) * (1.0 + r * 1.5)
            }
            FreyjaFilterMode::SvkHighpass => {
                let q = 0.707 + r * 10.0;
                self.svf.process(xin, fc, q, SvfMode::Hp12, sr)
            }
            FreyjaFilterMode::Formant => {
                // Vowel A / E / I / O / U 3-band formant morph (F1, F2, F3)
                const F1: [f32; 5] = [730.0, 530.0, 270.0, 570.0, 300.0];
                const F2: [f32; 5] = [1090.0, 1840.0, 2290.0, 840.0, 870.0];
                const F3: [f32; 5] = [2440.0, 2480.0, 3010.0, 2410.0, 2240.0];
                let vp = spec.vowel_pos.clamp(0.0, 1.0) * 4.0;
                let idx = (vp.floor() as usize).min(3);
                let frac = vp - idx as f32;
                let shift = (fc / 1000.0).clamp(0.35, 3.0);
                let max_f = sr * 0.43;
                let f1 = ((F1[idx] + frac * (F1[idx + 1] - F1[idx])) * shift).clamp(80.0, max_f);
                let f2 = ((F2[idx] + frac * (F2[idx + 1] - F2[idx])) * shift).clamp(80.0, max_f);
                let f3 = ((F3[idx] + frac * (F3[idx + 1] - F3[idx])) * shift).clamp(80.0, max_f);
                let q = 3.0 + r * 8.0;
                let b1 = self.formant_a.process(xin, f1, q, SvfMode::Bp12, sr);
                let b2 = self.formant_b.process(xin, f2, q, SvfMode::Bp12, sr);
                let b3 = self.formant_c.process(xin, f3, q * 1.15, SvfMode::Bp12, sr);
                (b1 + 0.72 * b2 + 0.45 * b3) * 1.65
            }
            FreyjaFilterMode::Comb => {
                let delay_samps = (sr / fc.max(60.0)).clamp(2.0, (COMB_BUF_LEN - 4) as f32);
                let fl = delay_samps.floor();
                let frac = delay_samps - fl;
                let i0 = self.comb_idx.wrapping_sub(fl as usize) & COMB_BUF_MASK;
                let i1 = self.comb_idx.wrapping_sub(fl as usize + 1) & COMB_BUF_MASK;
                let delayed =
                    self.comb_buf[i0] + frac * (self.comb_buf[i1] - self.comb_buf[i0]);
                // Sample-rate-invariant 1-pole HF damping (~9.2 kHz cutoff)
                let damp_hz = 9200.0_f32.min(sr * 0.45);
                let lp_a = (-TAU * damp_hz / sr).exp().clamp(0.0, 0.999);
                self.comb_lp = (1.0 - lp_a) * delayed + lp_a * self.comb_lp;
                let fb = (r * 0.88).clamp(0.0, 0.88);
                let v = fast_tanh(xin + fb * self.comb_lp);
                self.comb_buf[self.comb_idx] = v;
                self.comb_idx = (self.comb_idx + 1) & COMB_BUF_MASK;
                0.5 * (xin + delayed)
            }
            FreyjaFilterMode::RingMod => {
                let dt = (fc / sr).clamp(1e-6, 0.45);
                let carrier = (self.ring_phase * TAU).sin();
                self.ring_phase += dt;
                if self.ring_phase >= 1.0 {
                    self.ring_phase -= 1.0;
                }
                let mix = 0.35 + 0.65 * r;
                xin * (1.0 - mix) + (xin * carrier) * mix
            }
        }
    }
}

#[derive(Clone)]
struct FreyjaVoice {
    active: bool,
    sleep_gate: VoiceSleepGate,
    note: u8,
    velocity: f32,
    age: u64,
    current_note: f32,
    target_note: f32,
    pan_offset: f32,
    detune_st: f32,
    mpe_pressure: f32,
    mpe_pitch_offset: f32,
    mpe_timbre: f32,
    oscs: [OscState; 3],
    fil1: VoiceFilter,
    fil2: VoiceFilter,
    envs: [AdsrEnv; 3], // Voice Env1 (Amp), Env2 (Filter), Env3 (Mod)
    lfos: [LfoState; 3],
    rng: DetRng,
}

impl FreyjaVoice {
    fn new(voice_idx: usize) -> Self {
        let mut sleep_gate = VoiceSleepGate::from_hold_ms(20.0, 48_000.0);
        sleep_gate.sleep_now();
        Self {
            active: false,
            sleep_gate,
            note: 60,
            velocity: 0.0,
            age: 0,
            current_note: 60.0,
            target_note: 60.0,
            pan_offset: 0.0,
            detune_st: 0.0,
            mpe_pressure: 0.0,
            mpe_pitch_offset: 0.0,
            mpe_timbre: 0.0,
            oscs: [OscState::new(); 3],
            fil1: VoiceFilter::new(),
            fil2: VoiceFilter::new(),
            envs: [AdsrEnv::new(); 3],
            lfos: [LfoState::new(); 3],
            rng: DetRng::new(0xF8E7_A100_0000_0001u64.wrapping_add(voice_idx as u64 * 0x9E37_79B9)),
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        let was_asleep = self.sleep_gate.is_asleep();
        self.sleep_gate = VoiceSleepGate::from_hold_ms(20.0, sr);
        if was_asleep {
            self.sleep_gate.sleep_now();
        }
    }

    fn reset(&mut self, voice_idx: usize) {
        self.active = false;
        self.sleep_gate.sleep_now();
        self.velocity = 0.0;
        self.age = 0;
        self.mpe_pressure = 0.0;
        self.mpe_pitch_offset = 0.0;
        self.mpe_timbre = 0.0;
        for (i, osc) in self.oscs.iter_mut().enumerate() {
            osc.reset((voice_idx as f32 * 0.13) + (i as f32 * 0.29));
        }
        self.fil1.clear();
        self.fil2.clear();
        for e in &mut self.envs {
            e.reset();
        }
        for l in &mut self.lfos {
            l.reset();
        }
        self.rng = DetRng::new(0xF8E7_A100_0000_0001u64.wrapping_add(voice_idx as u64 * 0x9E37_79B9));
    }

    fn note_on(
        &mut self,
        note: u8,
        velocity: f32,
        age: u64,
        pan_offset: f32,
        detune_st: f32,
        glide: f32,
        voice_idx: usize,
    ) {
        let was_active = self.active && !self.sleep_gate.is_asleep();
        self.active = true;
        self.sleep_gate.wake();
        self.note = note;
        self.velocity = velocity.clamp(0.05, 1.0);
        self.age = age;
        self.target_note = note as f32;
        if !was_active || glide < 0.005 {
            self.current_note = note as f32;
        }
        self.pan_offset = pan_offset;
        self.detune_st = detune_st;
        self.mpe_pressure = 0.0;
        self.mpe_pitch_offset = 0.0;
        self.mpe_timbre = 0.0;
        if !was_active {
            for (i, osc) in self.oscs.iter_mut().enumerate() {
                osc.reset((voice_idx as f32 * 0.17) + (i as f32 * 0.37));
            }
            self.fil1.clear();
            self.fil2.clear();
        }
        for e in &mut self.envs {
            e.trigger();
        }
    }

    fn note_off(&mut self) {
        for e in &mut self.envs {
            e.release();
        }
    }
}

// ---------------------------------------------------------------------------
// Stereo FX Bus
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct StereoPhaser {
    ap_l: [f32; 4],
    ap_r: [f32; 4],
    fb_l: f32,
    fb_r: f32,
    lfo_phase: f32,
}

impl StereoPhaser {
    fn new() -> Self {
        Self {
            ap_l: [0.0; 4],
            ap_r: [0.0; 4],
            fb_l: 0.0,
            fb_r: 0.0,
            lfo_phase: 0.0,
        }
    }

    fn clear(&mut self) {
        self.ap_l = [0.0; 4];
        self.ap_r = [0.0; 4];
        self.fb_l = 0.0;
        self.fb_r = 0.0;
        self.lfo_phase = 0.0;
    }

    #[inline]
    fn ap_stage(x: f32, a: f32, state: &mut f32) -> f32 {
        let y = -a * x + *state;
        *state = x + a * y;
        y
    }

    #[inline]
    fn process(
        &mut self,
        in_l: f32,
        in_r: f32,
        rate_hz: f32,
        depth: f32,
        feedback: f32,
        mix: f32,
        sr: f32,
    ) -> (f32, f32) {
        self.lfo_phase += (rate_hz.clamp(0.05, 10.0) / sr).min(0.25);
        if self.lfo_phase >= 1.0 {
            self.lfo_phase -= 1.0;
        }
        let lfo_l = 0.5 + 0.5 * (self.lfo_phase * TAU).sin();
        let lfo_r = 0.5 + 0.5 * ((self.lfo_phase + 0.25) * TAU).sin();
        let f_l = (300.0 + lfo_l * depth.clamp(0.0, 1.0) * 3200.0).clamp(100.0, sr * 0.35);
        let f_r = (300.0 + lfo_r * depth.clamp(0.0, 1.0) * 3200.0).clamp(100.0, sr * 0.35);
        let t_l = (PI * f_l / sr).tan();
        let t_r = (PI * f_r / sr).tan();
        let a_l = ((1.0 - t_l) / (1.0 + t_l)).clamp(-0.98, 0.98);
        let a_r = ((1.0 - t_r) / (1.0 + t_r)).clamp(-0.98, 0.98);
        let fb = feedback.clamp(-0.82, 0.82);

        let mut yl = in_l + fb * self.fb_l;
        let mut yr = in_r + fb * self.fb_r;
        for i in 0..4 {
            yl = Self::ap_stage(yl, a_l, &mut self.ap_l[i]);
            yr = Self::ap_stage(yr, a_r, &mut self.ap_r[i]);
        }
        self.fb_l = fast_tanh(yl);
        self.fb_r = fast_tanh(yr);
        let m = mix.clamp(0.0, 1.0);
        (in_l * (1.0 - m) + yl * m, in_r * (1.0 - m) + yr * m)
    }
}

#[derive(Clone)]
struct ModDelayFx {
    buf_l: [f32; MOD_DELAY_LEN],
    buf_r: [f32; MOD_DELAY_LEN],
    idx: usize,
    lfo_phase: f32,
}

impl ModDelayFx {
    fn new() -> Self {
        Self {
            buf_l: [0.0; MOD_DELAY_LEN],
            buf_r: [0.0; MOD_DELAY_LEN],
            idx: 0,
            lfo_phase: 0.0,
        }
    }

    fn clear(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.idx = 0;
        self.lfo_phase = 0.0;
    }

    #[inline]
    fn read_lin(buf: &[f32; MOD_DELAY_LEN], idx: usize, delay: f32) -> f32 {
        let d = delay.clamp(1.0, (MOD_DELAY_LEN - 4) as f32);
        let fl = d.floor();
        let frac = d - fl;
        let i0 = idx.wrapping_sub(fl as usize) & MOD_DELAY_MASK;
        let i1 = idx.wrapping_sub(fl as usize + 1) & MOD_DELAY_MASK;
        buf[i0] + frac * (buf[i1] - buf[i0])
    }

    #[inline]
    fn process(
        &mut self,
        in_l: f32,
        in_r: f32,
        base_ms: f32,
        depth_ms: f32,
        rate_hz: f32,
        feedback: f32,
        mix: f32,
        sr: f32,
    ) -> (f32, f32) {
        self.lfo_phase += (rate_hz.clamp(0.05, 10.0) / sr).min(0.25);
        if self.lfo_phase >= 1.0 {
            self.lfo_phase -= 1.0;
        }
        let s_l = (self.lfo_phase * TAU).sin();
        let s_r = ((self.lfo_phase + 0.25) * TAU).sin();
        let d_l = (base_ms + depth_ms * (0.5 + 0.5 * s_l)) * 0.001 * sr;
        let d_r = (base_ms + depth_ms * (0.5 + 0.5 * s_r)) * 0.001 * sr;

        let wet_l = Self::read_lin(&self.buf_l, self.idx, d_l);
        let wet_r = Self::read_lin(&self.buf_r, self.idx, d_r);
        let fb = feedback.clamp(-0.82, 0.82);

        self.buf_l[self.idx] = fast_tanh(in_l + fb * wet_l);
        self.buf_r[self.idx] = fast_tanh(in_r + fb * wet_r);
        self.idx = (self.idx + 1) & MOD_DELAY_MASK;

        let m = mix.clamp(0.0, 1.0);
        (in_l * (1.0 - m) + wet_l * m, in_r * (1.0 - m) + wet_r * m)
    }
}

#[derive(Clone)]
struct StereoDelayFx {
    buf_l: [f32; STEREO_DELAY_LEN],
    buf_r: [f32; STEREO_DELAY_LEN],
    idx: usize,
    lp_l: f32,
    lp_r: f32,
}

impl StereoDelayFx {
    fn new() -> Self {
        Self {
            buf_l: [0.0; STEREO_DELAY_LEN],
            buf_r: [0.0; STEREO_DELAY_LEN],
            idx: 0,
            lp_l: 0.0,
            lp_r: 0.0,
        }
    }

    fn clear(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.idx = 0;
        self.lp_l = 0.0;
        self.lp_r = 0.0;
    }

    #[inline]
    fn process(
        &mut self,
        in_l: f32,
        in_r: f32,
        time_s: f32,
        feedback: f32,
        mix: f32,
        pingpong: bool,
        sr: f32,
    ) -> (f32, f32) {
        let max_samps = (STEREO_DELAY_LEN - 4) as f32;
        let d_l = (time_s.clamp(0.01, 1.5) * sr).clamp(4.0, max_samps);
        let d_r = if pingpong {
            (d_l * 0.75).clamp(4.0, max_samps)
        } else {
            d_l
        };
        let r_l = self.idx.wrapping_sub(d_l as usize) & STEREO_DELAY_MASK;
        let r_r = self.idx.wrapping_sub(d_r as usize) & STEREO_DELAY_MASK;
        let wet_l = self.buf_l[r_l];
        let wet_r = self.buf_r[r_r];

        self.lp_l = 0.72 * wet_l + 0.28 * self.lp_l;
        self.lp_r = 0.72 * wet_r + 0.28 * self.lp_r;
        let fb = feedback.clamp(0.0, 0.85);

        if pingpong {
            self.buf_l[self.idx] = fast_tanh(0.5 * (in_l + in_r) + fb * self.lp_r);
            self.buf_r[self.idx] = fast_tanh(fb * self.lp_l);
        } else {
            self.buf_l[self.idx] = fast_tanh(in_l + fb * self.lp_l);
            self.buf_r[self.idx] = fast_tanh(in_r + fb * self.lp_r);
        }
        self.idx = (self.idx + 1) & STEREO_DELAY_MASK;

        let m = mix.clamp(0.0, 1.0);
        (in_l + wet_l * m, in_r + wet_r * m)
    }
}

// ---------------------------------------------------------------------------
// Zero-allocation Arpeggiator
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct SimpleArp {
    held: [u8; 16],
    held_vel: [f32; 16],
    held_len: usize,
    step_idx: usize,
    up_dir: bool,
    phase: f32,
    active_note: Option<u8>,
    rng: DetRng,
}

impl SimpleArp {
    fn new() -> Self {
        Self {
            held: [0; 16],
            held_vel: [0.0; 16],
            held_len: 0,
            step_idx: 0,
            up_dir: true,
            phase: 1.0,
            active_note: None,
            rng: DetRng::new(0xA890_0001_55AA_33CC),
        }
    }

    fn reset(&mut self) {
        self.held_len = 0;
        self.step_idx = 0;
        self.up_dir = true;
        self.phase = 1.0;
        self.active_note = None;
        self.rng = DetRng::new(0xA890_0001_55AA_33CC);
    }

    fn note_on(&mut self, note: u8, vel: f32) {
        for i in 0..self.held_len {
            if self.held[i] == note {
                self.held_vel[i] = vel;
                return;
            }
        }
        if self.held_len < 16 {
            self.held[self.held_len] = note;
            self.held_vel[self.held_len] = vel;
            self.held_len += 1;
            // Insertion sort ascending
            let mut j = self.held_len - 1;
            while j > 0 && self.held[j - 1] > self.held[j] {
                self.held.swap(j - 1, j);
                self.held_vel.swap(j - 1, j);
                j -= 1;
            }
        }
    }

    fn note_off(&mut self, note: u8) {
        let mut idx = None;
        for i in 0..self.held_len {
            if self.held[i] == note {
                idx = Some(i);
                break;
            }
        }
        if let Some(pos) = idx {
            for j in pos..self.held_len - 1 {
                self.held[j] = self.held[j + 1];
                self.held_vel[j] = self.held_vel[j + 1];
            }
            self.held_len -= 1;
            if self.held_len == 0 {
                self.step_idx = 0;
                self.phase = 1.0;
            }
        }
    }

    #[inline]
    fn tick(&mut self, mode: u8, rate_hz: f32, octaves: u8, sr: f32) -> Option<(Option<u8>, u8, f32)> {
        if self.held_len == 0 {
            return None;
        }
        let dt = rate_hz.clamp(1.0, 20.0) / sr;
        self.phase += dt;
        if self.phase < 1.0 {
            return None;
        }
        self.phase -= 1.0;

        let oct_count = octaves.clamp(1, 4) as usize;
        let total = (self.held_len * oct_count).max(1);
        let idx = match mode % 4 {
            0 => {
                // Up
                let cur = self.step_idx % total;
                self.step_idx = (cur + 1) % total;
                cur
            }
            1 => {
                // Down
                let cur = self.step_idx % total;
                self.step_idx = (cur + 1) % total;
                total - 1 - cur
            }
            2 => {
                // UpDown
                let cur = self.step_idx.min(total - 1);
                if total > 1 {
                    if self.up_dir {
                        if cur + 1 >= total {
                            self.up_dir = false;
                            self.step_idx = cur.saturating_sub(1);
                        } else {
                            self.step_idx = cur + 1;
                        }
                    } else if cur == 0 {
                        self.up_dir = true;
                        self.step_idx = 1;
                    } else {
                        self.step_idx = cur - 1;
                    }
                }
                cur
            }
            _ => {
                // Random
                (self.rng.next_u32() as usize) % total
            }
        };
        let note_slot = idx % self.held_len;
        let oct = (idx / self.held_len) as u8;
        let out_note = self.held[note_slot].saturating_add(oct * 12).min(127);
        let vel = self.held_vel[note_slot];
        let prev = self.active_note;
        self.active_note = Some(out_note);
        Some((prev, out_note, vel))
    }
}

// ---------------------------------------------------------------------------
// SympFreyjaEngine
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct SympFreyjaEngine {
    sample_rate: f32,
    preset: FreyjaPreset,
    preset_index: usize,
    voices: Box<[FreyjaVoice; FREYJA_MAX_VOICES]>,
    /// Four lockstep 4-wide SIMD Cytomic ZDF-SVF banks for Filter 1 & Filter 2 SVF modes.
    simd_fil1: [SimdCytomicSvf4; FREYJA_MAX_VOICES / 4],
    simd_fil2: [SimdCytomicSvf4; FREYJA_MAX_VOICES / 4],
    voice_age_counter: u64,
    global_env: AdsrEnv,
    global_lfo: LfoState,
    global_rng: DetRng,
    pitch_bend_st: f32,
    mod_wheel: f32,
    tuning: TuningTable,
    arp: SimpleArp,
    // Smoothers for key live controls
    fil1_cut_smooth: Smoother,
    fil2_cut_smooth: Smoother,
    xy_x_smooth: Smoother,
    xy_y_smooth: Smoother,
    master_gain_smooth: Smoother,
    // 5-stage stereo FX bus
    dist_l: Adaa1Tanh,
    dist_r: Adaa1Tanh,
    phaser: StereoPhaser,
    flanger: Box<ModDelayFx>,
    chorus: Box<ModDelayFx>,
    delay: Box<StereoDelayFx>,
    reverb: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
}

#[inline(never)]
fn alloc_voices_boxed() -> Box<[FreyjaVoice; FREYJA_MAX_VOICES]> {
    Box::new(core::array::from_fn(FreyjaVoice::new))
}

#[inline(never)]
fn alloc_reverb_boxed(sr: f32) -> Box<PlateReverb> {
    Box::new(PlateReverb::new(sr))
}

#[inline(never)]
fn alloc_delay_boxed() -> Box<StereoDelayFx> {
    Box::new(StereoDelayFx::new())
}

#[inline(never)]
fn alloc_mod_delay_boxed() -> Box<ModDelayFx> {
    Box::new(ModDelayFx::new())
}

impl SympFreyjaEngine {
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        let preset = if FREYJA_FACTORY_PRESET_COUNT > 0 {
            FREYJA_FACTORY_PRESETS[0]
        } else {
            FreyjaPreset::init()
        };
        let mut engine = Self {
            sample_rate: sr,
            preset,
            preset_index: 0,
            voices: alloc_voices_boxed(),
            simd_fil1: [SimdCytomicSvf4::new(); FREYJA_MAX_VOICES / 4],
            simd_fil2: [SimdCytomicSvf4::new(); FREYJA_MAX_VOICES / 4],
            voice_age_counter: 0,
            global_env: AdsrEnv::new(),
            global_lfo: LfoState::new(),
            global_rng: DetRng::new(0x594D_5046_5245_594A),
            pitch_bend_st: 0.0,
            mod_wheel: 0.0,
            tuning: TuningTable::default(),
            arp: SimpleArp::new(),
            fil1_cut_smooth: Smoother::new(preset.fil1.cutoff_hz, 8.0, sr),
            fil2_cut_smooth: Smoother::new(preset.fil2.cutoff_hz, 8.0, sr),
            xy_x_smooth: Smoother::new(preset.xy_x, 10.0, sr),
            xy_y_smooth: Smoother::new(preset.xy_y, 10.0, sr),
            master_gain_smooth: Smoother::new(preset.amp_gain, 6.0, sr),
            dist_l: Adaa1Tanh::new(),
            dist_r: Adaa1Tanh::new(),
            phaser: StereoPhaser::new(),
            flanger: alloc_mod_delay_boxed(),
            chorus: alloc_mod_delay_boxed(),
            delay: alloc_delay_boxed(),
            reverb: alloc_reverb_boxed(sr),
            dc_l: SrDcBlocker::new(sr, 15.0),
            dc_r: SrDcBlocker::new(sr, 15.0),
        };
        for v in engine.voices.iter_mut() {
            v.set_sample_rate(sr);
        }
        engine.reset();
        engine
    }

    /// Number of voices currently awake and rendering audio.
    #[inline]
    pub fn active_voice_count(&self) -> usize {
        self.voices
            .iter()
            .filter(|v| v.active && !v.sleep_gate.is_asleep())
            .count()
    }

    /// Load an arbitrary `FreyjaPreset` (e.g. from `parse_odin_patch_bytes`). Zero-allocation.
    pub fn load_custom_preset(&mut self, preset: FreyjaPreset) {
        self.preset = preset;
        self.fil1_cut_smooth.reset(preset.fil1.cutoff_hz);
        self.fil2_cut_smooth.reset(preset.fil2.cutoff_hz);
        self.xy_x_smooth.reset(preset.xy_x);
        self.xy_y_smooth.reset(preset.xy_y);
        self.master_gain_smooth.reset(preset.amp_gain);
        self.reset();
    }

    pub fn current_preset(&self) -> &FreyjaPreset {
        &self.preset
    }

    /// Install a Scala `.scl` or custom 128-note microtuning table (zero-alloc, RT-safe).
    pub fn set_tuning(&mut self, tuning: TuningTable) {
        self.tuning = tuning;
    }

    /// Read the active 128-note microtuning table.
    pub fn tuning(&self) -> &TuningTable {
        &self.tuning
    }

    fn alloc_voice(&mut self) -> usize {
        for (i, v) in self.voices.iter().enumerate() {
            if !v.active || v.sleep_gate.is_asleep() {
                return i;
            }
        }
        // Voice stealing: pick oldest active voice
        let mut oldest_idx = 0;
        let mut oldest_age = u64::MAX;
        for (i, v) in self.voices.iter().enumerate() {
            if v.age < oldest_age {
                oldest_age = v.age;
                oldest_idx = i;
            }
        }
        oldest_idx
    }

    fn trigger_note_internal(&mut self, note: u8, velocity: f32) {
        let unison = (self.preset.unison as usize).clamp(1, 6);
        let detune_max = self.preset.unison_detune.clamp(0.0, 1.0) * 0.45;
        let width = self.preset.unison_width.clamp(0.0, 1.0);
        let glide = self.preset.glide;
        self.global_env.trigger();

        for u in 0..unison {
            let idx = self.alloc_voice();
            self.voice_age_counter = self.voice_age_counter.wrapping_add(1);
            let frac = if unison == 1 {
                0.0
            } else {
                (u as f32 / (unison - 1) as f32) * 2.0 - 1.0
            };
            let detune_st = frac * detune_max;
            let pan_offset = frac * width * 0.75;
            self.voices[idx].note_on(
                note,
                velocity,
                self.voice_age_counter,
                pan_offset,
                detune_st,
                glide,
                idx,
            );
        }
    }

    fn release_note_internal(&mut self, note: u8) {
        let mut any_held = false;
        for v in self.voices.iter_mut() {
            if v.active && v.note == note {
                v.note_off();
            } else if v.active && v.envs[0].stage != 4 {
                any_held = true;
            }
        }
        if !any_held {
            self.global_env.release();
        }
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 0.0 {
                    self.handle_event(SympEventKind::NoteOff { note });
                    return;
                }
                if self.preset.arp_on {
                    self.arp.note_on(note, velocity);
                } else {
                    self.trigger_note_internal(note, velocity);
                }
            }
            SympEventKind::NoteOff { note } => {
                if self.preset.arp_on {
                    self.arp.note_off(note);
                    if self.arp.held_len == 0 {
                        if let Some(prev) = self.arp.active_note.take() {
                            self.release_note_internal(prev);
                        }
                    }
                } else {
                    self.release_note_internal(note);
                }
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_st = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                let v = value.clamp(0.0, 1.0);
                match cc {
                    1 => self.mod_wheel = v,
                    12 | 74 => {
                        self.preset.xy_x = v;
                        self.xy_x_smooth.set_target(v);
                    }
                    13 | 71 => {
                        self.preset.xy_y = v;
                        self.xy_y_smooth.set_target(v);
                    }
                    123 => {
                        for v in self.voices.iter_mut() {
                            v.note_off();
                        }
                        self.arp.reset();
                    }
                    _ => {}
                }
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.mod_wheel = self.mod_wheel.max(pressure.clamp(0.0, 1.0));
            }
            SympEventKind::PolyPressure { note, pressure } => {
                let p = pressure.clamp(0.0, 1.0);
                for v in self.voices.iter_mut() {
                    if v.active && v.note == note {
                        v.mpe_pressure = p;
                    }
                }
            }
            SympEventKind::NotePitchOffset { note, semitones } => {
                let st = semitones.clamp(-48.0, 48.0);
                for v in self.voices.iter_mut() {
                    if v.active && v.note == note {
                        v.mpe_pitch_offset = st;
                    }
                }
            }
            SympEventKind::NoteTimbre { note, value } => {
                let t = value.clamp(-1.0, 1.0);
                for v in self.voices.iter_mut() {
                    if v.active && v.note == note {
                        v.mpe_timbre = t;
                    }
                }
            }
            SympEventKind::ParamSet { .. } => {}
        }
    }

    #[inline]
    fn is_svf_mode(mode: FreyjaFilterMode) -> bool {
        matches!(
            mode,
            FreyjaFilterMode::SvkLowpass
                | FreyjaFilterMode::SvkBandpass
                | FreyjaFilterMode::SvkHighpass
        )
    }

    #[inline]
    fn process_simd_svf_bank(
        bank_svf: &mut SimdCytomicSvf4,
        x: [f32; 4],
        cutoffs: [f32; 4],
        resos: [f32; 4],
        spec: &FreyjaFilterSpec,
        sr: f32,
    ) -> [f32; 4] {
        let drive = 1.0 + spec.saturation.clamp(0.0, 1.0) * 3.0;
        let use_sat = spec.saturation > 0.01;
        let inv_drive_sqrt = if use_sat { 1.0 / drive.sqrt() } else { 1.0 };

        let mut xin = [0.0_f32; 4];
        let mut qs = [0.707_f32; 4];
        let mut fc_clamped = [1000.0_f32; 4];
        for lane in 0..4 {
            xin[lane] = if use_sat {
                fast_tanh(x[lane] * drive) * inv_drive_sqrt
            } else {
                x[lane]
            };
            fc_clamped[lane] = cutoffs[lane].clamp(25.0, sr * 0.43);
            let r = resos[lane].clamp(0.0, 0.98);
            qs[lane] = match spec.mode {
                FreyjaFilterMode::SvkBandpass => 0.707 + r * 12.0,
                _ => 0.707 + r * 10.0,
            };
        }

        bank_svf.set_params(fc_clamped, qs, sr);
        let v0 = F32x4::from_array(xin);
        match spec.mode {
            FreyjaFilterMode::SvkLowpass => bank_svf.process_lp(v0).to_array(),
            FreyjaFilterMode::SvkBandpass => {
                let mut bp = bank_svf.process_bp(v0).to_array();
                for lane in 0..4 {
                    bp[lane] *= 1.0 + resos[lane].clamp(0.0, 0.98) * 1.5;
                }
                bp
            }
            FreyjaFilterMode::SvkHighpass => bank_svf.process_hp(v0).to_array(),
            _ => xin,
        }
    }

    #[inline]
    fn render_sample(&mut self) -> (f32, f32) {
        let sr = self.sample_rate;

        // Tick arpeggiator if enabled
        if self.preset.arp_on {
            if let Some((prev, next_note, vel)) = self.arp.tick(
                self.preset.arp_mode,
                self.preset.arp_rate_hz,
                self.preset.arp_octaves,
                sr,
            ) {
                if let Some(p) = prev {
                    self.release_note_internal(p);
                }
                self.trigger_note_internal(next_note, vel);
            }
        }

        let base_fil1_cut = self.fil1_cut_smooth.next();
        let base_fil2_cut = self.fil2_cut_smooth.next();
        let xy_x = self.xy_x_smooth.next();
        let xy_y = self.xy_y_smooth.next();
        let master_gain = self.master_gain_smooth.next();

        let env4 = self.global_env.next(&self.preset.envs[3], sr);
        let lfo4 = self.global_lfo.next(&self.preset.lfos[3], sr, &mut self.global_rng);

        let glide_coeff = if self.preset.glide > 0.002 {
            let tau = (self.preset.glide * 0.35 * sr).max(1.0);
            1.0 - (-1.0 / tau).exp()
        } else {
            1.0
        };

        let unison_scale = 1.0 / (self.preset.unison.max(1) as f32).sqrt();
        // Deterministic per-voice analog component variance (±4 cents, ±3% cutoff, ±0.28 stereo pan)
        const VOICE_SLOP_CENTS: [f32; 16] = [
            -3.8, 3.4, -2.2, 3.9, -3.1, 1.8, -1.2, 2.7,
            -2.9, 2.1, -3.5, 3.2, -1.6, 2.5, -0.9, 1.4,
        ];
        const VOICE_CUT_SLOP: [f32; 16] = [
            -0.028, 0.024, -0.016, 0.030, -0.022, 0.014, 0.026, -0.020,
            0.018, -0.025, 0.029, -0.012, 0.021, -0.019, 0.015, -0.027,
        ];
        const VOICE_PAN_SLOP: [f32; 16] = [
            -0.28, 0.28, -0.22, 0.22, -0.16, 0.16, -0.10, 0.10,
            -0.25, 0.25, -0.19, 0.19, -0.13, 0.13, -0.07, 0.07,
        ];
        let mut sum_l = 0.0_f32;
        let mut sum_r = 0.0_f32;
        let fil1_is_svf = Self::is_svf_mode(self.preset.fil1.mode);
        let fil2_is_svf = Self::is_svf_mode(self.preset.fil2.mode);

        // Process 16 voices as 4 lockstep 4-wide SIMD banks with bank-level VoiceSleepGate skipping.
        for bank in 0..(FREYJA_MAX_VOICES / 4) {
            let base_v = bank * 4;
            let bank_has_active = (0..4).any(|lane| {
                let v = &self.voices[base_v + lane];
                v.active && !v.sleep_gate.is_asleep()
            });
            if !bank_has_active {
                for lane in 0..4 {
                    self.voices[base_v + lane].active = false;
                }
                continue;
            }

            let mut lane_active = [false; 4];
            let mut lane_e1 = [0.0_f32; 4];
            let mut lane_amp_mod = [0.0_f32; 4];
            let mut lane_pan_mod = [0.0_f32; 4];
            let mut lane_f1_warm = [0.0_f32; 4];
            let mut lane_f1_cut = [1000.0_f32; 4];
            let mut lane_f1_res = [0.0_f32; 4];
            let mut lane_f2_in = [0.0_f32; 4];
            let mut lane_f2_cut = [1000.0_f32; 4];
            let mut lane_f2_res = [0.0_f32; 4];
            let mut any_lane_active = false;

            for lane in 0..4usize {
                let v_idx = base_v + lane;
                let voice = &mut self.voices[v_idx];
                if !voice.active || voice.sleep_gate.is_asleep() {
                    voice.active = false;
                    continue;
                }
                let e1 = voice.envs[0].next(&self.preset.envs[0], sr);
                if !voice.envs[0].is_active() {
                    voice.active = false;
                    voice.sleep_gate.sleep_now();
                    continue;
                }
                lane_active[lane] = true;
                lane_e1[lane] = e1;
                any_lane_active = true;

                let e2 = voice.envs[1].next(&self.preset.envs[1], sr);
                let e3 = voice.envs[2].next(&self.preset.envs[2], sr);

                let l1 = voice.lfos[0].next(&self.preset.lfos[0], sr, &mut voice.rng);
                let l2 = voice.lfos[1].next(&self.preset.lfos[1], sr, &mut voice.rng);
                let l3 = voice.lfos[2].next(&self.preset.lfos[2], sr, &mut voice.rng);

                // Glide
                voice.current_note += glide_coeff * (voice.target_note - voice.current_note);
                let note_pitch_norm = ((voice.current_note - 60.0) / 48.0).clamp(-1.0, 1.0);

                // Evaluate 9-slot mod matrix
                let mut osc_pitch_mod = [0.0_f32; 3];
                let mut osc_pos_mod = [0.0_f32; 3];
                let mut osc_vol_mod = [0.0_f32; 3];
                let mut f1_cut_mod = 0.0_f32;
                let mut f1_res_mod = 0.0_f32;
                let mut f2_cut_mod = 0.0_f32;
                let mut f2_res_mod = 0.0_f32;
                let mut amp_mod = 0.0_f32;
                let mut pan_mod = 0.0_f32;

                for slot in &self.preset.mod_matrix {
                    if slot.amount.abs() < 1e-5 {
                        continue;
                    }
                    let src_val = match slot.src {
                        FreyjaModSource::None => 0.0,
                        FreyjaModSource::Env1 => e1,
                        FreyjaModSource::Env2 => e2,
                        FreyjaModSource::Env3 => e3,
                        FreyjaModSource::Env4 => env4,
                        FreyjaModSource::Lfo1 => l1,
                        FreyjaModSource::Lfo2 => l2,
                        FreyjaModSource::Lfo3 => l3,
                        FreyjaModSource::Lfo4 => lfo4,
                        FreyjaModSource::Velocity => voice.velocity,
                        FreyjaModSource::ModWheel => self.mod_wheel,
                        FreyjaModSource::XyX => xy_x,
                        FreyjaModSource::XyY => xy_y,
                        FreyjaModSource::Pitch => note_pitch_norm,
                    };
                    let delta = src_val * slot.amount;
                    match slot.dst {
                        FreyjaModDest::None => {}
                        FreyjaModDest::Osc1Pitch => osc_pitch_mod[0] += delta * 12.0,
                        FreyjaModDest::Osc2Pitch => osc_pitch_mod[1] += delta * 12.0,
                        FreyjaModDest::Osc3Pitch => osc_pitch_mod[2] += delta * 12.0,
                        FreyjaModDest::Osc1Pos => osc_pos_mod[0] += delta,
                        FreyjaModDest::Osc2Pos => osc_pos_mod[1] += delta,
                        FreyjaModDest::Osc3Pos => osc_pos_mod[2] += delta,
                        FreyjaModDest::Osc1Vol => osc_vol_mod[0] += delta,
                        FreyjaModDest::Osc2Vol => osc_vol_mod[1] += delta,
                        FreyjaModDest::Osc3Vol => osc_vol_mod[2] += delta,
                        FreyjaModDest::Fil1Cutoff => f1_cut_mod += delta,
                        FreyjaModDest::Fil1Reso => f1_res_mod += delta * 0.5,
                        FreyjaModDest::Fil2Cutoff => f2_cut_mod += delta,
                        FreyjaModDest::Fil2Reso => f2_res_mod += delta * 0.5,
                        FreyjaModDest::Amp => amp_mod += delta * 0.5,
                        FreyjaModDest::Pan => pan_mod += delta,
                    }
                }
                lane_amp_mod[lane] = amp_mod;
                lane_pan_mod[lane] = pan_mod;

                let tuned_hz = self.tuning.note_to_hz_f32(voice.current_note);
                let slop_st = VOICE_SLOP_CENTS[v_idx & 15] * 0.01;
                let pitch_off_st =
                    voice.detune_st + slop_st + self.pitch_bend_st + voice.mpe_pitch_offset;
                let base_hz = if pitch_off_st.abs() > 1e-6 {
                    tuned_hz * 2.0_f32.powf(pitch_off_st / 12.0)
                } else {
                    tuned_hz
                };

                // 3 Oscillators + routing to Filter 1 & Filter 2
                let mut f1_in = 0.0_f32;
                let mut f2_in = 0.0_f32;
                for i in 0..3 {
                    let ospec = &self.preset.oscs[i];
                    let vol = (ospec.vol + osc_vol_mod[i]).clamp(0.0, 2.0);
                    if vol <= 1e-4 {
                        continue;
                    }
                    let s = voice.oscs[i].next(
                        ospec,
                        base_hz,
                        osc_pitch_mod[i],
                        osc_pos_mod[i] + voice.mpe_timbre * 0.5,
                        xy_x,
                        xy_y,
                        sr,
                        &mut voice.rng,
                    ) * vol;
                    if ospec.to_fil1 {
                        f1_in += s;
                    }
                    if ospec.to_fil2 {
                        f2_in += s;
                    }
                }

                let cut_slop = 1.0 + VOICE_CUT_SLOP[v_idx & 15];
                let f1_pre = f1_in * 0.62;
                lane_f1_warm[lane] = fast_tanh(f1_pre + 0.07 * f1_pre * f1_pre);
                let mpe_cut_oct = voice.mpe_pressure * 1.5 + voice.mpe_timbre * 1.25;
                let f1_oct_mod = (self.preset.fil1.env_amount * e2 + f1_cut_mod) * 4.5
                    + self.preset.fil1.kbd_follow * (voice.current_note - 60.0) / 12.0
                    + mpe_cut_oct;
                lane_f1_cut[lane] =
                    (base_fil1_cut * cut_slop * 2.0_f32.powf(f1_oct_mod.clamp(-6.0, 6.0)))
                        .clamp(25.0, sr * 0.43);
                lane_f1_res[lane] = (self.preset.fil1.reso + f1_res_mod).clamp(0.0, 0.96);

                lane_f2_in[lane] = f2_in;
                let f2_oct_mod = (self.preset.fil2.env_amount * e2 + f2_cut_mod) * 4.5
                    + self.preset.fil2.kbd_follow * (voice.current_note - 60.0) / 12.0
                    + mpe_cut_oct;
                lane_f2_cut[lane] =
                    (base_fil2_cut * cut_slop * 2.0_f32.powf(f2_oct_mod.clamp(-6.0, 6.0)))
                        .clamp(25.0, sr * 0.43);
                lane_f2_res[lane] = (self.preset.fil2.reso + f2_res_mod).clamp(0.0, 0.96);
            }

            if !any_lane_active {
                continue;
            }

            // Filter 1 (4-wide SIMD for SvkLowpass/Bandpass/Highpass, scalar for Ladder/Formant/Comb/Ring)
            let lane_f1_out = if fil1_is_svf {
                Self::process_simd_svf_bank(
                    &mut self.simd_fil1[bank],
                    lane_f1_warm,
                    lane_f1_cut,
                    lane_f1_res,
                    &self.preset.fil1,
                    sr,
                )
            } else {
                let mut out = [0.0_f32; 4];
                for lane in 0..4 {
                    if lane_active[lane] {
                        out[lane] = self.voices[base_v + lane].fil1.process(
                            lane_f1_warm[lane],
                            &self.preset.fil1,
                            lane_f1_cut[lane],
                            lane_f1_res[lane],
                            sr,
                        );
                    }
                }
                out
            };

            let mut lane_f2_warm = [0.0_f32; 4];
            for lane in 0..4 {
                if lane_active[lane] {
                    if self.preset.fil1_to_fil2 {
                        lane_f2_in[lane] += lane_f1_out[lane];
                    }
                    let f2_pre = lane_f2_in[lane] * 0.62;
                    lane_f2_warm[lane] = fast_tanh(f2_pre + 0.07 * f2_pre * f2_pre);
                }
            }

            // Filter 2 (4-wide SIMD for SvkLowpass/Bandpass/Highpass, scalar otherwise)
            let lane_f2_out = if fil2_is_svf {
                Self::process_simd_svf_bank(
                    &mut self.simd_fil2[bank],
                    lane_f2_warm,
                    lane_f2_cut,
                    lane_f2_res,
                    &self.preset.fil2,
                    sr,
                )
            } else {
                let mut out = [0.0_f32; 4];
                for lane in 0..4 {
                    if lane_active[lane] {
                        out[lane] = self.voices[base_v + lane].fil2.process(
                            lane_f2_warm[lane],
                            &self.preset.fil2,
                            lane_f2_cut[lane],
                            lane_f2_res[lane],
                            sr,
                        );
                    }
                }
                out
            };

            for lane in 0..4usize {
                if !lane_active[lane] {
                    continue;
                }
                let v_idx = base_v + lane;
                let voice = &mut self.voices[v_idx];
                let e1 = lane_e1[lane];

                let mut v_sig = 0.0_f32;
                if self.preset.fil1_to_amp {
                    v_sig += lane_f1_out[lane];
                }
                if self.preset.fil2_to_amp {
                    v_sig += lane_f2_out[lane];
                }

                let amp = e1
                    * (0.35 + 0.65 * voice.velocity)
                    * (1.0 + lane_amp_mod[lane]).clamp(0.0, 2.0)
                    * (1.0 + voice.mpe_pressure * 0.35)
                    * unison_scale;
                let out_sample = v_sig * amp;
                if voice.envs[0].stage == 1 {
                    voice.sleep_gate.wake();
                } else if voice.envs[0].stage == 4 || e1 <= 1e-4 {
                    if !voice.sleep_gate.update_sample(out_sample) {
                        voice.active = false;
                        continue;
                    }
                } else if out_sample.abs() > voice.sleep_gate.threshold() {
                    voice.sleep_gate.wake();
                }
                let natural_pan = if self.preset.unison <= 1 {
                    VOICE_PAN_SLOP[v_idx & 15]
                } else {
                    0.0
                };
                let pan = (self.preset.amp_pan
                    + voice.pan_offset
                    + natural_pan
                    + lane_pan_mod[lane])
                    .clamp(-1.0, 1.0);
                let angle = (pan + 1.0) * 0.25 * PI;
                sum_l += out_sample * angle.cos();
                sum_r += out_sample * angle.sin();
            }
        }

        let mut l = sum_l * 0.72;
        let mut r = sum_r * 0.72;

        // Stage 1: ADAA1 Distortion
        if self.preset.dist_on && self.preset.dist_mix > 0.001 {
            let gain = 1.0 + self.preset.dist_boost.clamp(0.0, 1.0) * 7.0;
            let dl = self.dist_l.process(l * gain);
            let dr = self.dist_r.process(r * gain);
            let m = self.preset.dist_mix.clamp(0.0, 1.0);
            l = l * (1.0 - m) + dl * m;
            r = r * (1.0 - m) + dr * m;
        }

        // Stage 2: Stereo Phaser
        if self.preset.phaser_on && self.preset.phaser_mix > 0.001 {
            (l, r) = self.phaser.process(
                l,
                r,
                self.preset.phaser_rate,
                self.preset.phaser_depth,
                self.preset.phaser_feedback,
                self.preset.phaser_mix,
                sr,
            );
        }

        // Stage 3: Flanger & Chorus
        if self.preset.flanger_on && self.preset.flanger_mix > 0.001 {
            (l, r) = self.flanger.process(
                l,
                r,
                1.2,
                self.preset.flanger_depth.clamp(0.0, 1.0) * 5.0,
                self.preset.flanger_rate,
                self.preset.flanger_feedback,
                self.preset.flanger_mix,
                sr,
            );
        }
        if self.preset.chorus_on && self.preset.chorus_mix > 0.001 {
            (l, r) = self.chorus.process(
                l,
                r,
                7.0,
                self.preset.chorus_depth.clamp(0.0, 1.0) * 6.0,
                self.preset.chorus_rate,
                self.preset.chorus_feedback,
                self.preset.chorus_mix,
                sr,
            );
        }

        // Stage 4: Stereo Ping-Pong Delay
        if self.preset.delay_on && self.preset.delay_mix > 0.001 {
            (l, r) = self.delay.process(
                l,
                r,
                self.preset.delay_time_s,
                self.preset.delay_feedback,
                self.preset.delay_mix,
                self.preset.delay_pingpong,
                sr,
            );
        }

        // Stage 5: Dattorro Plate Reverb
        if self.preset.reverb_on && self.preset.reverb_mix > 0.001 {
            let (rl, rr) = self.reverb.process(l, r, self.preset.reverb_size, self.preset.reverb_damp);
            let m = self.preset.reverb_mix.clamp(0.0, 1.0);
            l = l * (1.0 - 0.35 * m) + rl * m;
            r = r * (1.0 - 0.35 * m) + rr * m;
        }

        // DC blocker + Master Gain + Limiter (guaranteed peak <= 1.0)
        l = self.dc_l.process(l * master_gain);
        r = self.dc_r.process(r * master_gain);
        (fast_tanh(l) * 0.96, fast_tanh(r) * 0.96)
    }
}

impl SympInstrument for SympFreyjaEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.freyja"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Freyja"
    }

    fn category(&self) -> &'static str {
        "Synth"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        FREYJA_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.preset.oscs[0].mode as u8 as f32,
            1 => self.preset.oscs[0].wave as f32,
            2 => self.preset.oscs[0].oct as f32,
            3 => self.preset.oscs[0].semi as f32,
            4 => self.preset.oscs[0].vol,
            5 => self.preset.oscs[0].position,
            6 => self.preset.oscs[1].mode as u8 as f32,
            7 => self.preset.oscs[1].oct as f32,
            8 => self.preset.oscs[1].semi as f32,
            9 => self.preset.oscs[1].vol,
            10 => self.preset.oscs[1].position,
            11 => self.preset.oscs[2].mode as u8 as f32,
            12 => self.preset.oscs[2].oct as f32,
            13 => self.preset.oscs[2].vol,
            14 => self.preset.oscs[2].position,
            15 => self.preset.fil1.mode as u8 as f32,
            16 => self.preset.fil1.cutoff_hz,
            17 => self.preset.fil1.reso,
            18 => self.preset.fil1.saturation,
            19 => self.preset.fil1.env_amount,
            20 => self.preset.fil1.kbd_follow,
            21 => self.preset.fil2.mode as u8 as f32,
            22 => self.preset.fil2.cutoff_hz,
            23 => self.preset.fil2.reso,
            24 => if self.preset.fil1_to_fil2 { 1.0 } else { 0.0 },
            25 => self.preset.envs[0].attack_s,
            26 => self.preset.envs[0].decay_s,
            27 => self.preset.envs[0].sustain,
            28 => self.preset.envs[0].release_s,
            29 => self.preset.envs[1].attack_s,
            30 => self.preset.envs[1].decay_s,
            31 => self.preset.envs[1].sustain,
            32 => self.preset.envs[1].release_s,
            33 => self.preset.lfos[0].freq_hz,
            34 => self.preset.lfos[0].wave as f32,
            35 => self.preset.xy_x,
            36 => self.preset.xy_y,
            37 => self.preset.dist_mix,
            38 => self.preset.chorus_mix,
            39 => self.preset.delay_mix,
            40 => self.preset.reverb_mix,
            41 => self.preset.unison as f32,
            42 => self.preset.glide,
            43 => self.preset.amp_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = FREYJA_PARAM_SPECS.get(id as usize) else {
            return;
        };
        let v = spec.clamp(if value.is_finite() { value } else { spec.default });
        match id {
            0 => self.preset.oscs[0].mode = FreyjaOscMode::from_u32(v as u32),
            1 => self.preset.oscs[0].wave = v as u8,
            2 => self.preset.oscs[0].oct = v as i8,
            3 => self.preset.oscs[0].semi = v as i8,
            4 => self.preset.oscs[0].vol = v,
            5 => {
                self.preset.oscs[0].position = v;
                self.preset.oscs[0].pw = (0.05 + v * 0.9).clamp(0.05, 0.95);
            }
            6 => self.preset.oscs[1].mode = FreyjaOscMode::from_u32(v as u32),
            7 => self.preset.oscs[1].oct = v as i8,
            8 => self.preset.oscs[1].semi = v as i8,
            9 => self.preset.oscs[1].vol = v,
            10 => {
                self.preset.oscs[1].position = v;
                self.preset.oscs[1].pw = (0.05 + v * 0.9).clamp(0.05, 0.95);
            }
            11 => self.preset.oscs[2].mode = FreyjaOscMode::from_u32(v as u32),
            12 => self.preset.oscs[2].oct = v as i8,
            13 => self.preset.oscs[2].vol = v,
            14 => {
                self.preset.oscs[2].position = v;
                self.preset.oscs[2].pw = (0.05 + v * 0.9).clamp(0.05, 0.95);
            }
            15 => self.preset.fil1.mode = FreyjaFilterMode::from_u32(v as u32),
            16 => {
                self.preset.fil1.cutoff_hz = v;
                self.fil1_cut_smooth.set_target(v);
            }
            17 => self.preset.fil1.reso = v,
            18 => self.preset.fil1.saturation = v,
            19 => self.preset.fil1.env_amount = v,
            20 => self.preset.fil1.kbd_follow = v,
            21 => self.preset.fil2.mode = FreyjaFilterMode::from_u32(v as u32),
            22 => {
                self.preset.fil2.cutoff_hz = v;
                self.fil2_cut_smooth.set_target(v);
            }
            23 => self.preset.fil2.reso = v,
            24 => self.preset.fil1_to_fil2 = v > 0.5,
            25 => self.preset.envs[0].attack_s = v,
            26 => self.preset.envs[0].decay_s = v,
            27 => self.preset.envs[0].sustain = v,
            28 => self.preset.envs[0].release_s = v,
            29 => self.preset.envs[1].attack_s = v,
            30 => self.preset.envs[1].decay_s = v,
            31 => self.preset.envs[1].sustain = v,
            32 => self.preset.envs[1].release_s = v,
            33 => self.preset.lfos[0].freq_hz = v,
            34 => self.preset.lfos[0].wave = v as u8,
            35 => {
                self.preset.xy_x = v;
                self.xy_x_smooth.set_target(v);
            }
            36 => {
                self.preset.xy_y = v;
                self.xy_y_smooth.set_target(v);
            }
            37 => {
                self.preset.dist_mix = v;
                self.preset.dist_on = v > 0.001;
            }
            38 => {
                self.preset.chorus_mix = v;
                self.preset.chorus_on = v > 0.001;
            }
            39 => {
                self.preset.delay_mix = v;
                self.preset.delay_on = v > 0.001;
            }
            40 => {
                self.preset.reverb_mix = v;
                self.preset.reverb_on = v > 0.001;
            }
            41 => self.preset.unison = v as u8,
            42 => self.preset.glide = v,
            43 => {
                self.preset.amp_gain = v;
                self.master_gain_smooth.set_target(v);
            }
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        FREYJA_FACTORY_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        let clamped = index.min(FREYJA_FACTORY_PRESET_COUNT.saturating_sub(1));
        let p = &FREYJA_FACTORY_PRESETS[clamped];
        PresetMeta {
            index: clamped,
            name: p.name,
            category: p.category,
            author: p.author,
        }
    }

    fn load_preset(&mut self, index: usize) {
        let clamped = index.min(FREYJA_FACTORY_PRESET_COUNT.saturating_sub(1));
        self.preset_index = clamped;
        self.load_custom_preset(FREYJA_FACTORY_PRESETS[clamped]);
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.sample_rate = sr.max(8000.0);
        for v in self.voices.iter_mut() {
            v.set_sample_rate(self.sample_rate);
        }
        self.fil1_cut_smooth.set_time_ms(8.0, self.sample_rate);
        self.fil2_cut_smooth.set_time_ms(8.0, self.sample_rate);
        self.xy_x_smooth.set_time_ms(10.0, self.sample_rate);
        self.xy_y_smooth.set_time_ms(10.0, self.sample_rate);
        self.master_gain_smooth.set_time_ms(6.0, self.sample_rate);
        self.reverb.set_sample_rate(self.sample_rate);
        self.dc_l.set_sample_rate(self.sample_rate, 15.0);
        self.dc_r.set_sample_rate(self.sample_rate, 15.0);
    }

    fn reset(&mut self) {
        self.voice_age_counter = 0;
        for (i, v) in self.voices.iter_mut().enumerate() {
            v.reset(i);
        }
        for b in 0..(FREYJA_MAX_VOICES / 4) {
            self.simd_fil1[b].clear();
            self.simd_fil2[b].clear();
        }
        self.global_env.reset();
        self.global_lfo.reset();
        self.global_rng = DetRng::new(0x594D_5046_5245_594A);
        self.pitch_bend_st = 0.0;
        self.mod_wheel = 0.0;
        self.arp.reset();
        self.dist_l.clear();
        self.dist_r.clear();
        self.phaser.clear();
        self.flanger.clear();
        self.chorus.clear();
        self.delay.clear();
        self.reverb.clear();
        self.dc_l.clear();
        self.dc_r.clear();
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len().min(out_r.len());
        let mut ev_idx = 0usize;
        for i in 0..n {
            while ev_idx < events.len() && events[ev_idx].sample_offset as usize <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }
            let (l, r) = self.render_sample();
            out_l[i] = l;
            out_r[i] = r;
        }
        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Native `.odin` JUCE binary ValueTree importer (zero external dependencies)
// ---------------------------------------------------------------------------

struct VtCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> VtCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_u8(&mut self) -> Option<u8> {
        let b = *self.buf.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    fn read_varint(&mut self) -> Option<usize> {
        let n = self.read_u8()? as usize;
        if n > 4 || self.pos + n > self.buf.len() {
            return None;
        }
        let mut val = 0usize;
        for i in 0..n {
            val |= (self.buf[self.pos + i] as usize) << (8 * i);
        }
        self.pos += n;
        Some(val)
    }

    fn read_cstr(&mut self) -> Option<&'a str> {
        let start = self.pos;
        let rel_end = self.buf[start..].iter().position(|&b| b == 0)?;
        self.pos = start + rel_end + 1;
        core::str::from_utf8(&self.buf[start..start + rel_end]).ok()
    }

    fn read_var_number_or_str(&mut self) -> Option<(Option<f64>, Option<&'a str>)> {
        let size = self.read_varint()?;
        if size == 0 {
            return Some((None, None));
        }
        if self.pos + size > self.buf.len() {
            return None;
        }
        let end = self.pos + size;
        let vtype = self.buf[self.pos];
        let p = self.pos + 1;
        self.pos = end;
        match vtype {
            1 if p + 4 <= end => {
                let v = i32::from_le_bytes([
                    self.buf[p],
                    self.buf[p + 1],
                    self.buf[p + 2],
                    self.buf[p + 3],
                ]);
                Some((Some(v as f64), None))
            }
            2 => Some((Some(1.0), None)),
            3 => Some((Some(0.0), None)),
            4 if p + 8 <= end => {
                let v = f64::from_le_bytes([
                    self.buf[p],
                    self.buf[p + 1],
                    self.buf[p + 2],
                    self.buf[p + 3],
                    self.buf[p + 4],
                    self.buf[p + 5],
                    self.buf[p + 6],
                    self.buf[p + 7],
                ]);
                Some((Some(v), None))
            }
            5 if p < end => {
                let s_end = if self.buf[end - 1] == 0 { end - 1 } else { end };
                let s = core::str::from_utf8(&self.buf[p..s_end]).ok();
                Some((None, s))
            }
            6 if p + 8 <= end => {
                let v = i64::from_le_bytes([
                    self.buf[p],
                    self.buf[p + 1],
                    self.buf[p + 2],
                    self.buf[p + 3],
                    self.buf[p + 4],
                    self.buf[p + 5],
                    self.buf[p + 6],
                    self.buf[p + 7],
                ]);
                Some((Some(v as f64), None))
            }
            _ => Some((None, None)),
        }
    }
}

fn db_to_lin_clamped(db: f32) -> f32 {
    if !db.is_finite() || db <= -59.5 {
        return 0.0;
    }
    10.0_f32.powf(db.clamp(-60.0, 12.0) / 20.0).clamp(0.0, 2.0)
}

fn map_odin_osc_type(code: i32) -> (FreyjaOscMode, bool) {
    match code {
        1 => (FreyjaOscMode::Analog, false),
        2 => (FreyjaOscMode::Analog, true),
        3 | 20 | 22 => (FreyjaOscMode::Wavetable, true),
        4 => (FreyjaOscMode::Multi, true),
        5 => (FreyjaOscMode::Vector, true),
        6 | 21 => (FreyjaOscMode::Chiptune, true),
        7 => (FreyjaOscMode::Fm, true),
        8 => (FreyjaOscMode::Pm, true),
        15 => (FreyjaOscMode::Noise, true),
        _ => (FreyjaOscMode::Analog, true),
    }
}

fn map_odin_filter_type(code: i32) -> FreyjaFilterMode {
    match code {
        1 => FreyjaFilterMode::Bypass,
        2 => FreyjaFilterMode::Ladder24,
        3 => FreyjaFilterMode::Ladder12,
        4 | 5 => FreyjaFilterMode::SvkBandpass,
        6 | 7 | 25 => FreyjaFilterMode::SvkHighpass,
        15 | 24 => FreyjaFilterMode::SvkLowpass,
        19 => FreyjaFilterMode::DiodeLadder,
        30 => FreyjaFilterMode::Comb,
        35 => FreyjaFilterMode::Formant,
        40 => FreyjaFilterMode::RingMod,
        _ => FreyjaFilterMode::Ladder24,
    }
}

fn map_odin_mod_source(code: i32) -> FreyjaModSource {
    match code {
        200 => FreyjaModSource::Env1,
        201 => FreyjaModSource::Env2,
        202 => FreyjaModSource::Env3,
        203 => FreyjaModSource::Env4,
        300 => FreyjaModSource::Lfo1,
        301 => FreyjaModSource::Lfo2,
        302 => FreyjaModSource::Lfo3,
        303 => FreyjaModSource::Lfo4,
        400 => FreyjaModSource::XyX,
        401 => FreyjaModSource::XyY,
        402 => FreyjaModSource::ModWheel,
        404 => FreyjaModSource::Pitch,
        405 => FreyjaModSource::Velocity,
        _ => FreyjaModSource::None,
    }
}

fn map_odin_mod_dest(code: i32) -> FreyjaModDest {
    match code {
        2 | 3 => FreyjaModDest::Osc1Pitch,
        102 | 103 => FreyjaModDest::Osc2Pitch,
        202 | 203 => FreyjaModDest::Osc3Pitch,
        4 => FreyjaModDest::Osc1Vol,
        104 => FreyjaModDest::Osc2Vol,
        204 => FreyjaModDest::Osc3Vol,
        10 | 20 | 21 | 30 | 31 | 50 | 60 => FreyjaModDest::Osc1Pos,
        110 | 120 | 121 | 130 | 131 | 150 | 160 => FreyjaModDest::Osc2Pos,
        210 | 220 | 221 | 230 | 231 | 250 | 260 => FreyjaModDest::Osc3Pos,
        301 => FreyjaModDest::Fil1Cutoff,
        302 => FreyjaModDest::Fil1Reso,
        401 => FreyjaModDest::Fil2Cutoff,
        402 => FreyjaModDest::Fil2Reso,
        900 => FreyjaModDest::Amp,
        901 => FreyjaModDest::Pan,
        _ => FreyjaModDest::None,
    }
}

fn apply_param(preset: &mut FreyjaPreset, id: &str, v: f32) {
    if !v.is_finite() {
        return;
    }
    match id {
        "osc1_oct" => preset.oscs[0].oct = v.clamp(-4.0, 4.0) as i8,
        "osc1_semi" => preset.oscs[0].semi = v.clamp(-12.0, 12.0) as i8,
        "osc1_fine" => preset.oscs[0].fine = v.clamp(-100.0, 100.0),
        "osc1_vol" => preset.oscs[0].vol = db_to_lin_clamped(v),
        "osc1_pulsewidth" => preset.oscs[0].pw = v.clamp(0.05, 0.95),
        "osc1_position" | "osc1_detune" => preset.oscs[0].position = v.clamp(0.0, 1.0),
        "osc1_drift" => preset.oscs[0].drift = v.clamp(0.0, 1.0),
        "osc1_exp_fm" => preset.oscs[0].fm_exp = v > 0.5,
        "osc1_fm" => preset.oscs[0].fm_amount = v.clamp(0.0, 1.0),

        "osc2_oct" => preset.oscs[1].oct = v.clamp(-4.0, 4.0) as i8,
        "osc2_semi" => preset.oscs[1].semi = v.clamp(-12.0, 12.0) as i8,
        "osc2_fine" => preset.oscs[1].fine = v.clamp(-100.0, 100.0),
        "osc2_vol" => preset.oscs[1].vol = db_to_lin_clamped(v),
        "osc2_pulsewidth" => preset.oscs[1].pw = v.clamp(0.05, 0.95),
        "osc2_position" | "osc2_detune" => preset.oscs[1].position = v.clamp(0.0, 1.0),
        "osc2_drift" => preset.oscs[1].drift = v.clamp(0.0, 1.0),
        "osc2_exp_fm" => preset.oscs[1].fm_exp = v > 0.5,
        "osc2_fm" => preset.oscs[1].fm_amount = v.clamp(0.0, 1.0),

        "osc3_oct" => preset.oscs[2].oct = v.clamp(-4.0, 4.0) as i8,
        "osc3_semi" => preset.oscs[2].semi = v.clamp(-12.0, 12.0) as i8,
        "osc3_fine" => preset.oscs[2].fine = v.clamp(-100.0, 100.0),
        "osc3_vol" => preset.oscs[2].vol = db_to_lin_clamped(v),
        "osc3_pulsewidth" => preset.oscs[2].pw = v.clamp(0.05, 0.95),
        "osc3_position" | "osc3_detune" => preset.oscs[2].position = v.clamp(0.0, 1.0),
        "osc3_drift" => preset.oscs[2].drift = v.clamp(0.0, 1.0),
        "osc3_exp_fm" => preset.oscs[2].fm_exp = v > 0.5,
        "osc3_fm" => preset.oscs[2].fm_amount = v.clamp(0.0, 1.0),

        "fil1_osc1" => preset.oscs[0].to_fil1 = v > 0.5,
        "fil1_osc2" => preset.oscs[1].to_fil1 = v > 0.5,
        "fil1_osc3" => preset.oscs[2].to_fil1 = v > 0.5,
        "fil2_osc1" => preset.oscs[0].to_fil2 = v > 0.5,
        "fil2_osc2" => preset.oscs[1].to_fil2 = v > 0.5,
        "fil2_osc3" => preset.oscs[2].to_fil2 = v > 0.5,
        "fil2_fil1" => preset.fil1_to_fil2 = v > 0.5,
        "fil1_to_amp" => preset.fil1_to_amp = v > 0.5,
        "fil2_to_amp" => preset.fil2_to_amp = v > 0.5,

        "fil1_freq" => preset.fil1.cutoff_hz = v.clamp(20.0, 20000.0),
        "fil1_res" => preset.fil1.reso = v.clamp(0.0, 0.96),
        "fil1_saturation" => preset.fil1.saturation = v.clamp(0.0, 1.0),
        "fil1_env" => preset.fil1.env_amount = v.clamp(-1.0, 1.0),
        "fil1_kbd" => preset.fil1.kbd_follow = v.clamp(0.0, 1.0),
        "fil1_formant_transition" => preset.fil1.vowel_pos = v.clamp(0.0, 1.0),

        "fil2_freq" => preset.fil2.cutoff_hz = v.clamp(20.0, 20000.0),
        "fil2_res" => preset.fil2.reso = v.clamp(0.0, 0.96),
        "fil2_saturation" => preset.fil2.saturation = v.clamp(0.0, 1.0),
        "fil2_env" => preset.fil2.env_amount = v.clamp(-1.0, 1.0),
        "fil2_kbd" => preset.fil2.kbd_follow = v.clamp(0.0, 1.0),
        "fil2_formant_transition" => preset.fil2.vowel_pos = v.clamp(0.0, 1.0),

        "env1_attack" => preset.envs[0].attack_s = v.clamp(0.001, 10.0),
        "env1_decay" => preset.envs[0].decay_s = v.clamp(0.001, 10.0),
        "env1_sustain" => preset.envs[0].sustain = v.clamp(0.0, 1.0),
        "env1_release" => preset.envs[0].release_s = v.clamp(0.001, 10.0),
        "env2_attack" => preset.envs[1].attack_s = v.clamp(0.001, 10.0),
        "env2_decay" => preset.envs[1].decay_s = v.clamp(0.001, 10.0),
        "env2_sustain" => preset.envs[1].sustain = v.clamp(0.0, 1.0),
        "env2_release" => preset.envs[1].release_s = v.clamp(0.001, 10.0),
        "env3_attack" => preset.envs[2].attack_s = v.clamp(0.001, 10.0),
        "env3_decay" => preset.envs[2].decay_s = v.clamp(0.001, 10.0),
        "env3_sustain" => preset.envs[2].sustain = v.clamp(0.0, 1.0),
        "env3_release" => preset.envs[2].release_s = v.clamp(0.001, 10.0),
        "env4_attack" => preset.envs[3].attack_s = v.clamp(0.001, 10.0),
        "env4_decay" => preset.envs[3].decay_s = v.clamp(0.001, 10.0),
        "env4_sustain" => preset.envs[3].sustain = v.clamp(0.0, 1.0),
        "env4_release" => preset.envs[3].release_s = v.clamp(0.001, 10.0),

        "lfo1_freq" => preset.lfos[0].freq_hz = v.clamp(0.05, 40.0),
        "lfo2_freq" => preset.lfos[1].freq_hz = v.clamp(0.05, 40.0),
        "lfo3_freq" => preset.lfos[2].freq_hz = v.clamp(0.05, 40.0),
        "lfo4_freq" => preset.lfos[3].freq_hz = v.clamp(0.05, 40.0),

        "xy_x" => preset.xy_x = v.clamp(0.0, 1.0),
        "xy_y" => preset.xy_y = v.clamp(0.0, 1.0),
        "unison_detune" => preset.unison_detune = v.clamp(0.0, 1.0),
        "unison_width" => preset.unison_width = v.clamp(0.0, 1.0),
        "glide" => preset.glide = v.clamp(0.0, 1.0),
        "amp_gain" => preset.amp_gain = db_to_lin_clamped(v),
        "amp_pan" => preset.amp_pan = v.clamp(-1.0, 1.0),

        "dist_boost" => preset.dist_boost = v.clamp(0.0, 1.0),
        "dist_drywet" => preset.dist_mix = v.clamp(0.0, 1.0),
        "phaser_on" => preset.phaser_on = v > 0.5,
        "phaser_rate" => preset.phaser_rate = v.clamp(0.05, 10.0),
        "phaser_mod" => preset.phaser_depth = v.clamp(0.0, 1.0),
        "phaser_feedback" => preset.phaser_feedback = v.clamp(-0.85, 0.85),
        "phaser_drywet" => preset.phaser_mix = v.clamp(0.0, 1.0),
        "flanger_on" => preset.flanger_on = v > 0.5,
        "flanger_rate" => preset.flanger_rate = v.clamp(0.05, 10.0),
        "flanger_amount" => preset.flanger_depth = v.clamp(0.0, 1.0),
        "flanger_feedback" => preset.flanger_feedback = v.clamp(-0.85, 0.85),
        "flanger_drywet" => preset.flanger_mix = v.clamp(0.0, 1.0),
        "chorus_on" => preset.chorus_on = v > 0.5,
        "chorus_rate" => preset.chorus_rate = v.clamp(0.05, 8.0),
        "chorus_amount" => preset.chorus_depth = v.clamp(0.0, 1.0),
        "chorus_feedback" => preset.chorus_feedback = v.clamp(-0.85, 0.85),
        "chorus_drywet" => preset.chorus_mix = v.clamp(0.0, 1.0),
        "delay_on" => preset.delay_on = v > 0.5,
        "delay_time" => preset.delay_time_s = v.clamp(0.02, 1.5),
        "delay_feedback" => preset.delay_feedback = v.clamp(0.0, 0.88),
        "delay_wet" => preset.delay_mix = v.clamp(0.0, 1.0),
        "delay_pingpong" => preset.delay_pingpong = v > 0.5,
        "reverb_on" => preset.reverb_on = v > 0.5,
        "rev_mid_hall" => preset.reverb_size = ((v - 1.0) / 7.0).clamp(0.1, 0.95),
        "rev_hf_damp" => preset.reverb_damp = (1.0 - (v - 500.0) / 15500.0).clamp(0.05, 0.95),
        "rev_drywet" => preset.reverb_mix = v.clamp(0.0, 1.0),
        "arp_on" => preset.arp_on = v > 0.5,
        _ => {}
    }
}

fn parse_vt_node(
    cur: &mut VtCursor<'_>,
    preset: &mut FreyjaPreset,
    osc_enabled: &mut [bool; 3],
    depth: usize,
) -> Option<()> {
    if depth > 8 {
        return None;
    }
    let name = cur.read_cstr()?;
    let num_props = cur.read_varint()?;
    let mut param_id: Option<&str> = None;
    let mut param_val: Option<f64> = None;

    for _ in 0..num_props {
        let key = cur.read_cstr()?;
        let (num, s) = cur.read_var_number_or_str()?;
        if name == "PARAM" {
            if key == "id" {
                param_id = s;
            } else if key == "value" {
                param_val = num;
            }
        } else if let Some(n) = num {
            let nf = n as f32;
            match name {
                "osc" => match key {
                    "osc1_type" => {
                        let (m, en) = map_odin_osc_type(n as i32);
                        preset.oscs[0].mode = m;
                        osc_enabled[0] = en;
                    }
                    "osc2_type" => {
                        let (m, en) = map_odin_osc_type(n as i32);
                        preset.oscs[1].mode = m;
                        osc_enabled[1] = en;
                    }
                    "osc3_type" => {
                        let (m, en) = map_odin_osc_type(n as i32);
                        preset.oscs[2].mode = m;
                        osc_enabled[2] = en;
                    }
                    "osc1_analog_wave" => preset.oscs[0].wave = (n as i32).clamp(0, 7) as u8,
                    "osc2_analog_wave" => preset.oscs[1].wave = (n as i32).clamp(0, 7) as u8,
                    "osc3_analog_wave" => preset.oscs[2].wave = (n as i32).clamp(0, 7) as u8,
                    "osc1_carrier_ratio" => preset.oscs[0].carrier_ratio = nf.clamp(1.0, 16.0),
                    "osc2_carrier_ratio" => preset.oscs[1].carrier_ratio = nf.clamp(1.0, 16.0),
                    "osc3_carrier_ratio" => preset.oscs[2].carrier_ratio = nf.clamp(1.0, 16.0),
                    "osc1_modulator_ratio" => preset.oscs[0].mod_ratio = nf.clamp(1.0, 16.0),
                    "osc2_modulator_ratio" => preset.oscs[1].mod_ratio = nf.clamp(1.0, 16.0),
                    "osc3_modulator_ratio" => preset.oscs[2].mod_ratio = nf.clamp(1.0, 16.0),
                    _ => {}
                },
                "misc" => match key {
                    "fil1_type" => preset.fil1.mode = map_odin_filter_type(n as i32),
                    "fil2_type" => preset.fil2.mode = map_odin_filter_type(n as i32),
                    "dist_on" => preset.dist_on = nf > 0.5,
                    "unison_voices" => preset.unison = (n as i32).clamp(1, 6) as u8,
                    "arp_direction" => preset.arp_mode = ((n as i32).max(0) % 4) as u8,
                    "arp_octaves" => preset.arp_octaves = (n as i32).clamp(1, 4) as u8,
                    "BPM" => preset.arp_rate_hz = ((nf / 60.0) * 4.0).clamp(1.0, 20.0),
                    _ => {}
                },
                "lfo" => match key {
                    "lfo1_wave" => preset.lfos[0].wave = (n as i32).clamp(0, 4) as u8,
                    "lfo2_wave" => preset.lfos[1].wave = (n as i32).clamp(0, 4) as u8,
                    "lfo3_wave" => preset.lfos[2].wave = (n as i32).clamp(0, 4) as u8,
                    "lfo4_wave" => preset.lfos[3].wave = (n as i32).clamp(0, 4) as u8,
                    _ => {}
                },
                "mod" => {
                    if let Some(rest) = key.strip_prefix("source_row_") {
                        if let Ok(r) = rest.parse::<usize>() {
                            if r < 9 {
                                preset.mod_matrix[r].src = map_odin_mod_source(n as i32);
                            }
                        }
                    } else if let Some(rest) = key.strip_prefix("dest_1_row_") {
                        if let Ok(r) = rest.parse::<usize>() {
                            if r < 9 {
                                preset.mod_matrix[r].dst = map_odin_mod_dest(n as i32);
                            }
                        }
                    } else if let Some(rest) = key.strip_prefix("amount_0_row_") {
                        if let Ok(r) = rest.parse::<usize>() {
                            if r < 9 {
                                preset.mod_matrix[r].amount = nf.clamp(-1.0, 1.0);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if let (Some(id), Some(val)) = (param_id, param_val) {
        apply_param(preset, id, val as f32);
    }

    let num_children = cur.read_varint()?;
    for _ in 0..num_children {
        parse_vt_node(cur, preset, osc_enabled, depth + 1)?;
    }
    Some(())
}

/// Parse a raw `.odin` binary ValueTree patch into a `FreyjaPreset`.
///
/// Zero external dependencies, panic-free on malformed input, and suitable for loading
/// user patches from PresetShare or ProducersBuzz directly at runtime.
pub fn parse_odin_patch_bytes(bytes: &[u8]) -> Option<FreyjaPreset> {
    if bytes.len() < 8 {
        return None;
    }
    let mut cur = VtCursor::new(bytes);
    let mut preset = FreyjaPreset::init();
    preset.name = "Imported Patch";
    preset.category = "User";
    preset.author = "External";
    let mut osc_enabled = [true, false, false];
    parse_vt_node(&mut cur, &mut preset, &mut osc_enabled, 0)?;

    for i in 0..3 {
        if !osc_enabled[i] {
            preset.oscs[i].vol = 0.0;
        }
    }
    if !preset.oscs.iter().any(|o| o.to_fil1 || o.to_fil2) {
        preset.oscs[0].to_fil1 = true;
    }
    if !preset.fil1_to_amp && !preset.fil2_to_amp {
        preset.fil1_to_amp = true;
    }
    for slot in &mut preset.mod_matrix {
        if slot.src == FreyjaModSource::None || slot.dst == FreyjaModDest::None {
            slot.amount = 0.0;
        }
    }
    Some(preset)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::{boxed::Box};
    use super::*;

    #[test]
    fn all_factory_presets_render_finite_bounded_audio() {
        let mut engine = Box::new(SympFreyjaEngine::new(48_000.0));
        let count = engine.preset_count();
        assert_eq!(count, FREYJA_FACTORY_PRESET_COUNT);
        assert!(count >= 260, "Expected >= 260 factory presets, got {count}");

        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 60,
                velocity: 0.85,
            },
        }];
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];
        let mut audible_count = 0usize;

        for idx in 0..count {
            engine.load_preset(idx);
            let meta = engine.preset_meta(idx);
            assert!(!meta.name.is_empty());

            let mut peak = 0.0_f32;
            for blk in 0..16 {
                let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
                engine.process(evs, &mut out_l, &mut out_r);
                for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                    assert!(l.is_finite() && r.is_finite(), "Non-finite sample on preset {idx} ({})", meta.name);
                    peak = peak.max(l.abs()).max(r.abs());
                }
            }
            assert!(peak <= 1.0, "Limiter violated on preset {idx} ({}): peak={peak}", meta.name);
            if peak > 1e-4 {
                audible_count += 1;
            }
        }
        assert!(
            audible_count > count * 85 / 100,
            "Expected >85% presets audible on C4 trigger, got {audible_count}/{count}"
        );
    }

    #[test]
    fn all_params_round_trip() {
        let mut engine = Box::new(SympFreyjaEngine::new(48_000.0));
        let specs = engine.param_specs();
        assert!(specs.len() >= 32, "Expected >= 32 params, got {}", specs.len());
        for spec in specs {
            let mid = spec.clamp(0.5 * (spec.min + spec.max));
            engine.set_param(spec.id, mid);
            let got = engine.get_param(spec.id);
            assert!(
                (got - mid).abs() < 1e-3,
                "Param {} ({}) did not round-trip: set {mid}, got {got}",
                spec.id,
                spec.name
            );
        }
    }

    #[test]
    fn parse_real_odin_patch_file() {
        let path = "/Users/xmacbookm5/Projects/symp/research/odin2/assets/Soundbanks/Factory Presets/Arps & Sequences/Arp Charger [RM].odin";
        let bytes = std::fs::read(path).expect("factory .odin file should exist");
        let preset = parse_odin_patch_bytes(&bytes).expect("should parse .odin ValueTree");
        assert_eq!(preset.fil1.mode, FreyjaFilterMode::DiodeLadder);
        assert!(preset.dist_on);
        assert!(preset.chorus_on);
        assert!(preset.flanger_on);

        let mut engine = Box::new(SympFreyjaEngine::new(48_000.0));
        engine.load_custom_preset(preset);
        let evs = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 60,
                velocity: 0.9,
            },
        }];
        let mut l = [0.0_f32; 128];
        let mut r = [0.0_f32; 128];
        engine.process(&evs, &mut l, &mut r);
        for (&sl, &sr) in l.iter().zip(r.iter()) {
            assert!(sl.is_finite() && sr.is_finite());
            assert!(sl.abs() <= 1.0 && sr.abs() <= 1.0);
        }
        // Malformed bytes must return None without panicking
        assert!(parse_odin_patch_bytes(&[0, 1, 2]).is_none());
        assert!(parse_odin_patch_bytes(b"corrupt\x00\xff\xff\xff\xff").is_none());
    }

    #[test]
    fn bit_deterministic_and_sample_rate_invariant() {
        let mut a = Box::new(SympFreyjaEngine::new(48_000.0));
        let mut b = Box::new(SympFreyjaEngine::new(48_000.0));
        a.load_preset(5);
        b.load_preset(5);
        let evs = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 64,
                velocity: 0.85,
            },
        }];
        let mut al = [0.0_f32; 256];
        let mut ar = [0.0_f32; 256];
        let mut bl = [0.0_f32; 256];
        let mut br = [0.0_f32; 256];
        a.process(&evs, &mut al, &mut ar);
        b.process(&evs, &mut bl, &mut br);
        assert_eq!(al, bl);
        assert_eq!(ar, br);

        // 48 kHz vs 96 kHz sample-rate invariance: both render finite, bounded, comparable RMS
        let mut e48 = Box::new(SympFreyjaEngine::new(48_000.0));
        let mut e96 = Box::new(SympFreyjaEngine::new(96_000.0));
        e48.load_preset(10);
        e96.load_preset(10);
        let mut l48 = [0.0_f32; 256];
        let mut r48 = [0.0_f32; 256];
        let mut l96 = [0.0_f32; 512];
        let mut r96 = [0.0_f32; 512];
        let mut energy48 = 0.0_f32;
        let mut energy96 = 0.0_f32;
        for blk in 0..8 {
            let e: &[SympEvent] = if blk == 0 { &evs } else { &[] };
            e48.process(e, &mut l48, &mut r48);
            e96.process(e, &mut l96, &mut r96);
            for &s in &l48 {
                assert!(s.is_finite() && s.abs() <= 1.0);
                energy48 += s * s;
            }
            for &s in &l96 {
                assert!(s.is_finite() && s.abs() <= 1.0);
                energy96 += s * s;
            }
        }
        let rms48 = (energy48 / (8.0 * 256.0)).sqrt();
        let rms96 = (energy96 / (8.0 * 512.0)).sqrt();
        assert!(rms48 > 1e-3 && rms96 > 1e-3, "Expected audible output: rms48={rms48}, rms96={rms96}");
        let ratio = (rms48 / rms96).max(rms96 / rms48);
        assert!(ratio < 2.0, "Sample rate RMS diverged too far: rms48={rms48}, rms96={rms96}");
    }

    #[test]
    fn zdf_ladders_stable_at_extreme_cutoff_and_max_resonance() {
        let modes = [
            FreyjaFilterMode::Ladder24,
            FreyjaFilterMode::Ladder12,
            FreyjaFilterMode::DiodeLadder,
        ];
        let sample_rates = [48_000.0_f32, 96_000.0_f32];

        for mode in modes {
            for sr in sample_rates {
                let mut filt = VoiceFilter::new();
                let mut spec = FreyjaFilterSpec::default_lp();
                spec.mode = mode;
                spec.cutoff_hz = 18_000.0;
                spec.reso = 0.98;
                spec.saturation = 0.85;

                let mut peak = 0.0_f32;
                let mut energy = 0.0_f32;
                // Drive with impulse + high-amplitude multi-tone + silence tail
                let total = (sr * 0.08) as usize;
                for n in 0..total {
                    let x = if n == 0 {
                        1.0
                    } else if n < total / 2 {
                        let t = n as f32 / sr;
                        0.7 * (TAU * 440.0 * t).sin() + 0.5 * (TAU * 7300.0 * t).sin()
                    } else {
                        0.0
                    };
                    let y = filt.process(x, &spec, 18_000.0, 0.98, sr);
                    assert!(
                        y.is_finite(),
                        "Non-finite output for {mode:?} at sr={sr}, n={n}: y={y}"
                    );
                    assert!(
                        y.abs() <= 4.0,
                        "Unbounded output for {mode:?} at sr={sr}, n={n}: y={y}"
                    );
                    peak = peak.max(y.abs());
                    energy += y * y;
                }
                assert!(
                    peak > 0.05 && energy > 1e-2,
                    "Expected audible response for {mode:?} at sr={sr}: peak={peak}"
                );
                // Verify silence tail does not blow up
                let tail_y = filt.process(0.0, &spec, 18_000.0, 0.98, sr);
                assert!(
                    tail_y.is_finite() && tail_y.abs() < 2.0,
                    "Silence tail unstable for {mode:?} at sr={sr}: tail_y={tail_y}"
                );
            }
        }
    }

    #[test]
    fn comb_damping_sample_rate_invariant_48k_vs_96k() {
        let mut spec = FreyjaFilterSpec::default_lp();
        spec.mode = FreyjaFilterMode::Comb;
        spec.cutoff_hz = 440.0;
        spec.reso = 0.85;
        spec.saturation = 0.0;

        let run_comb_rms = |sr: f32| -> (f32, f32) {
            let mut filt = VoiceFilter::new();
            let dur_s = 0.06_f32;
            let total = (sr * dur_s) as usize;
            let mid = total / 2;
            let mut early_e = 0.0_f32;
            let mut late_e = 0.0_f32;
            // Excite with a band-limited 2 ms burst so both 48k and 96k receive identical energy
            let burst_len = (sr * 0.002) as usize;
            for n in 0..total {
                let x = if n < burst_len {
                    let t = n as f32 / sr;
                    let win = 0.5 * (1.0 - (TAU * n as f32 / burst_len as f32).cos());
                    win * (0.5 * (TAU * 1200.0 * t).sin() + 0.5 * (TAU * 5500.0 * t).sin())
                } else {
                    0.0
                };
                let y = filt.process(x, &spec, 440.0, 0.85, sr);
                assert!(y.is_finite() && y.abs() <= 2.5, "Comb unstable at sr={sr}: y={y}");
                if n >= burst_len && n < mid {
                    early_e += y * y;
                } else if n >= mid {
                    late_e += y * y;
                }
            }
            let early_rms = (early_e / (mid - burst_len) as f32).sqrt();
            let late_rms = (late_e / (total - mid) as f32).sqrt();
            (early_rms, late_rms)
        };

        let (e48, l48) = run_comb_rms(48_000.0);
        let (e96, l96) = run_comb_rms(96_000.0);
        assert!(e48 > 1e-3 && e96 > 1e-3, "Expected comb ring: e48={e48}, e96={e96}");
        assert!(l48 > 1e-4 && l96 > 1e-4, "Expected comb tail: l48={l48}, l96={l96}");

        // Compare late/early decay ratio between 48 kHz and 96 kHz (sample-rate invariance)
        let decay48 = l48 / e48;
        let decay96 = l96 / e96;
        let ratio = (decay48 / decay96).max(decay96 / decay48);
        assert!(
            ratio < 1.25,
            "Comb damping diverged between 48k and 96k: decay48={decay48:.4}, decay96={decay96:.4}, ratio={ratio:.4}"
        );
    }

    #[test]
    fn formant_three_band_vowel_morph_finite_and_distinct() {
        for sr in [48_000.0_f32, 96_000.0_f32] {
            let mut rms_by_vowel = [0.0_f32; 5];
            for (v_idx, &vp) in [0.0_f32, 0.25, 0.5, 0.75, 1.0].iter().enumerate() {
                let mut filt = VoiceFilter::new();
                let mut spec = FreyjaFilterSpec::default_lp();
                spec.mode = FreyjaFilterMode::Formant;
                spec.vowel_pos = vp;
                spec.cutoff_hz = 1000.0;
                spec.reso = 0.5;
                let mut e = 0.0_f32;
                let n_samps = (sr * 0.02) as usize;
                for n in 0..n_samps {
                    let t = n as f32 / sr;
                    // Rich harmonic source (saw-like sum up to 3.5 kHz) to excite F1, F2, F3
                    let x = 0.4 * (TAU * 300.0 * t).sin()
                        + 0.35 * (TAU * 1200.0 * t).sin()
                        + 0.35 * (TAU * 2500.0 * t).sin();
                    let y = filt.process(x, &spec, 1000.0, 0.5, sr);
                    assert!(y.is_finite() && y.abs() < 6.0);
                    e += y * y;
                }
                rms_by_vowel[v_idx] = (e / n_samps as f32).sqrt();
                assert!(rms_by_vowel[v_idx] > 0.05);
            }
            // Different vowels must yield measurably different responses
            let min_r = rms_by_vowel.iter().copied().fold(f32::INFINITY, f32::min);
            let max_r = rms_by_vowel.iter().copied().fold(0.0_f32, f32::max);
            assert!(max_r > min_r * 1.05, "Formant vowels too similar at sr={sr}: {rms_by_vowel:?}");
        }
    }

    #[test]
    fn voice_sleep_gate_puts_silent_voices_to_sleep() {
        let mut engine = Box::new(SympFreyjaEngine::new(48_000.0));
        let mut preset = FreyjaPreset::init();
        preset.envs[0] = FreyjaEnvSpec::new(0.002, 0.02, 0.0, 0.01); // Zero-sustain pluck
        preset.reverb_on = false;
        preset.delay_on = false;
        engine.load_custom_preset(preset);

        assert_eq!(engine.active_voice_count(), 0);

        let note_on = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 60,
                velocity: 0.9,
            },
        }];
        let mut l = [0.0_f32; 256];
        let mut r = [0.0_f32; 256];
        engine.process(&note_on, &mut l, &mut r);
        assert_eq!(engine.active_voice_count(), 1);
        assert!(l.iter().any(|&s| s.abs() > 1e-3), "Expected audible attack");

        // Render ~250 ms without NoteOff; zero-sustain pluck must decay and sleep automatically
        for _ in 0..48 {
            engine.process(&[], &mut l, &mut r);
        }
        assert_eq!(
            engine.active_voice_count(),
            0,
            "Zero-sustain voice should be gated asleep after decay"
        );
    }

    fn freyja_estimate_fundamental_hz(samples: &[f32], sample_rate: f32) -> f32 {
        let start = samples.len() / 4;
        let mut crossings = 0usize;
        let mut first_idx = None;
        let mut last_idx = 0usize;
        for i in (start + 1)..samples.len() {
            if samples[i - 1] <= 0.0 && samples[i] > 0.0 {
                if first_idx.is_none() {
                    first_idx = Some(i);
                } else {
                    crossings += 1;
                }
                last_idx = i;
            }
        }
        let first = first_idx.expect("expected zero crossings in steady-state signal");
        assert!(crossings >= 4, "expected at least 4 cycles, got {crossings}");
        let avg_period = (last_idx - first) as f32 / crossings as f32;
        sample_rate / avg_period
    }

    #[test]
    fn scl_microtuning_shifts_pitch_accurately() {
        let sr = 48_000.0_f32;
        let mut preset = FreyjaPreset::init();
        preset.oscs[0].mode = FreyjaOscMode::Analog;
        preset.oscs[0].wave = 3; // Pure sine
        preset.oscs[0].position = 0.0;
        preset.oscs[0].drift = 0.0;
        preset.oscs[0].vol = 1.0;
        preset.fil1.cutoff_hz = 12_000.0;
        preset.fil1.reso = 0.0;
        preset.fil1.env_amount = 0.0;
        preset.envs[0] = FreyjaEnvSpec::new(0.002, 0.05, 1.0, 0.05);
        preset.unison = 1;
        preset.unison_detune = 0.0;
        preset.dist_on = false;
        preset.phaser_on = false;
        preset.flanger_on = false;
        preset.chorus_on = false;
        preset.delay_on = false;
        preset.reverb_on = false;

        let scl_ji = "\
! 5-limit JI
5-limit Just Intonation
 7
 9/8
 5/4
 4/3
 3/2
 5/3
 15/8
 2/1
";
        let ji_table = TuningTable::from_scl(scl_ji, 60, 261.62558).unwrap();

        let render_note_hz = |tuning: Option<TuningTable>| -> f32 {
            let mut engine = Box::new(SympFreyjaEngine::new(sr));
            engine.load_custom_preset(preset);
            if let Some(t) = tuning {
                engine.set_tuning(t);
            }
            let ev = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn { note: 61, velocity: 0.9 },
            }];
            let mut l = vec![0.0_f32; 8192];
            let mut r = vec![0.0_f32; 8192];
            engine.process(&ev, &mut l, &mut r);
            freyja_estimate_fundamental_hz(&l, sr)
        };

        let hz_12tet = render_note_hz(None);
        let hz_ji = render_note_hz(Some(ji_table));

        // 12-TET MIDI 61 = 277.18 Hz; 5-limit JI degree 1 (9/8 above C4) = 294.33 Hz
        assert!(
            (hz_12tet - 277.18).abs() < 2.0,
            "expected ~277.18 Hz in 12-TET, got {hz_12tet:.2} Hz"
        );
        assert!(
            (hz_ji - 294.33).abs() < 2.0,
            "expected ~294.33 Hz in 5-limit JI (9/8), got {hz_ji:.2} Hz"
        );
    }

    #[test]
    fn mpe_per_note_expression_affects_only_targeted_voice() {
        let sr = 48_000.0_f32;
        let mut preset = FreyjaPreset::init();
        preset.oscs[0].mode = FreyjaOscMode::Wavetable;
        preset.oscs[0].position = 0.1;
        preset.oscs[0].drift = 0.0;
        preset.oscs[0].vol = 1.0;
        preset.fil1.cutoff_hz = 600.0;
        preset.fil1.reso = 0.2;
        preset.fil1.env_amount = 0.0;
        preset.envs[0] = FreyjaEnvSpec::new(0.002, 0.05, 1.0, 0.05);
        preset.unison = 1;
        preset.unison_detune = 0.0;
        preset.dist_on = false;
        preset.phaser_on = false;
        preset.flanger_on = false;
        preset.chorus_on = false;
        preset.delay_on = false;
        preset.reverb_on = false;

        // 1. Voice-level isolation with 2 simultaneous notes + zero-alloc check
        let mut engine = Box::new(SympFreyjaEngine::new(sr));
        engine.load_custom_preset(preset);
        let events = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 67, velocity: 0.85 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::NotePitchOffset { note: 67, semitones: 5.0 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::NoteTimbre { note: 67, value: 0.75 } },
            SympEvent { sample_offset: 16, kind: SympEventKind::PolyPressure { note: 67, pressure: 0.6 } },
        ];
        let mut l = [0.0_f32; 512];
        let mut r = [0.0_f32; 512];
        crate::tests::assert_zero_allocs("freyja_mpe", || {
            engine.process(&events, &mut l, &mut r);
        });

        let v60 = engine.voices.iter().find(|v| v.active && v.note == 60).unwrap();
        let v67 = engine.voices.iter().find(|v| v.active && v.note == 67).unwrap();
        assert_eq!(v60.mpe_pitch_offset, 0.0);
        assert_eq!(v60.mpe_timbre, 0.0);
        assert_eq!(v60.mpe_pressure, 0.0);
        assert!((v67.mpe_pitch_offset - 5.0).abs() < 1e-6);
        assert!((v67.mpe_timbre - 0.75).abs() < 1e-6);
        assert!((v67.mpe_pressure - 0.6).abs() < 1e-6);

        // 2. Audio-level isolation: MPE for note 67 does NOT alter note 60; MPE for note 60 DOES alter it
        let mut eng_base = Box::new(SympFreyjaEngine::new(sr));
        eng_base.load_custom_preset(preset);
        let mut eng_other = Box::new(SympFreyjaEngine::new(sr));
        eng_other.load_custom_preset(preset);
        let mut eng_target = Box::new(SympFreyjaEngine::new(sr));
        eng_target.load_custom_preset(preset);

        let mut lb = vec![0.0_f32; 4096];
        let mut rb = vec![0.0_f32; 4096];
        let mut lo = vec![0.0_f32; 4096];
        let mut ro = vec![0.0_f32; 4096];
        let mut lt = vec![0.0_f32; 4096];
        let mut rt = vec![0.0_f32; 4096];

        eng_base.process(
            &[SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } }],
            &mut lb,
            &mut rb,
        );
        eng_other.process(
            &[
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::NotePitchOffset { note: 67, semitones: 7.0 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteTimbre { note: 67, value: 0.9 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::PolyPressure { note: 67, pressure: 0.9 } },
            ],
            &mut lo,
            &mut ro,
        );
        eng_target.process(
            &[
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.85 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::NotePitchOffset { note: 60, semitones: 7.0 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteTimbre { note: 60, value: 0.9 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::PolyPressure { note: 60, pressure: 0.9 } },
            ],
            &mut lt,
            &mut rt,
        );

        assert_eq!(lb, lo, "MPE targeting note 67 must not affect note 60 audio");
        let max_diff = lb
            .iter()
            .zip(lt.iter())
            .fold(0.0_f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            max_diff > 0.05,
            "MPE targeting note 60 must audibly change output (max_diff={max_diff})"
        );
    }

    #[test]
    fn freyja_punch_loudness_crest_and_stereo_width_calibrated() {
        let sr = 48_000.0_f32;
        let mut eng = Box::new(SympFreyjaEngine::new(sr));
        eng.load_preset(0);
        eng.reset();
        let chord = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.9 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 64, velocity: 0.85 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 67, velocity: 0.85 } },
        ];
        let mut l = vec![0.0_f32; 12_000];
        let mut r = vec![0.0_f32; 12_000];
        crate::tests::assert_zero_allocs("freyja_punch", || {
            eng.process(&chord, &mut l, &mut r);
        });
        let mut sum_sq = 0.0_f64;
        let mut peak = 0.0_f32;
        let mut side_sq = 0.0_f64;
        let mut mid_sq = 0.0_f64;
        for (&sl, &sr_s) in l.iter().zip(r.iter()) {
            assert!(sl.is_finite() && sr_s.is_finite());
            peak = peak.max(sl.abs()).max(sr_s.abs());
            sum_sq += (sl * sl + sr_s * sr_s) as f64;
            let m = 0.5 * (sl + sr_s) as f64;
            let s = 0.5 * (sl - sr_s) as f64;
            mid_sq += m * m;
            side_sq += s * s;
        }
        let rms = (sum_sq / (2.0 * l.len() as f64)).sqrt() as f32;
        let rms_db = 20.0 * rms.max(1e-9).log10();
        let crest_db = 20.0 * (peak / rms.max(1e-9)).log10();
        let width = (side_sq / mid_sq.max(1e-12)).sqrt();
        assert!(peak <= 1.0, "Freyja peak exceeded 1.0: {peak}");
        assert!(rms_db > -22.0 && rms_db < -6.0, "Freyja RMS out of calibrated range: {rms_db:.2} dBFS");
        assert!(crest_db > 3.0, "Freyja crest factor too flat: {crest_db:.2} dB");
        assert!(width > 0.05, "Freyja poly chord should have stereo width, got {width:.4}");
    }

    #[test]
    fn freyja_simd_svf4_matches_scalar_cytomic_svf_within_1e4() {
        let sr = 48_000.0_f32;
        let cutoffs = [320.0_f32, 950.0, 2600.0, 6200.0];
        let resos = [0.20_f32, 0.45, 0.65, 0.80];

        for mode in [
            FreyjaFilterMode::SvkLowpass,
            FreyjaFilterMode::SvkBandpass,
            FreyjaFilterMode::SvkHighpass,
        ] {
            let mut spec = FreyjaFilterSpec::default_lp();
            spec.mode = mode;
            spec.saturation = 0.25;
            let mut scalar: [VoiceFilter; 4] = core::array::from_fn(|_| VoiceFilter::new());
            let mut simd = SimdCytomicSvf4::new();
            let mut max_err = 0.0_f32;

            crate::tests::assert_zero_allocs("freyja_simd_svf4_parity", || {
                for i in 0..512usize {
                    let t = i as f32 / sr;
                    let x = [
                        (TAU * 110.0 * t).sin(),
                        (TAU * 261.6 * t).sin(),
                        (TAU * 587.3 * t).sin(),
                        (TAU * 1318.5 * t).sin(),
                    ];
                    let mut sc_out = [0.0_f32; 4];
                    for lane in 0..4 {
                        sc_out[lane] =
                            scalar[lane].process(x[lane], &spec, cutoffs[lane], resos[lane], sr);
                    }
                    let simd_out = SympFreyjaEngine::process_simd_svf_bank(
                        &mut simd, x, cutoffs, resos, &spec, sr,
                    );
                    for lane in 0..4 {
                        max_err = max_err.max((sc_out[lane] - simd_out[lane]).abs());
                    }
                }
            });

            assert!(
                max_err < 1e-4,
                "Freyja SimdCytomicSvf4 diverged from scalar VoiceFilter on {mode:?}: max_err={max_err}"
            );
        }
    }
}
