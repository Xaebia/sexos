// SPDX-License-Identifier: GPL-3.0-only
//! Project SYMP — Parameter schema, expressive MPE/CC curves, events, and lock-free UI telemetry.
//!
//! Designed with zero external dependencies and zero heap allocations in real-time structures
//! so desktop (`std`) and SexOS (`no_std`) share an identical data contract.

#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(test)]
extern crate std;

#[cfg(all(not(feature = "std"), not(test)))]
pub(crate) mod no_std_math {
    pub trait FloatExt {
        fn abs(self) -> f32;
        fn round(self) -> f32;
        fn powf(self, exp: f32) -> f32;
    }

    #[inline]
    fn floor_f32(x: f32) -> f32 {
        if x.is_nan() || x >= 8_388_608.0 || x <= -8_388_608.0 {
            return x;
        }
        let i = x as i32;
        let fi = i as f32;
        if x < fi { fi - 1.0 } else { fi }
    }

    #[inline]
    fn exp2_f32(x: f32) -> f32 {
        if x.is_nan() {
            return f32::NAN;
        }
        if x <= -126.0 {
            return 0.0;
        }
        if x >= 127.0 {
            return f32::INFINITY;
        }
        let fl = floor_f32(x);
        let i = fl as i32;
        let f = x - fl;
        let p = 1.0
            + f * (0.693_147_2
                + f * (0.240_226_5
                    + f * (0.055_504_1 + f * (0.009_618_1 + f * 0.001_333_4))));
        let scale = f32::from_bits(((i + 127) as u32) << 23);
        p * scale
    }

    #[inline]
    fn log2_f32(x: f32) -> f32 {
        const LOG2_E: f32 = 1.442_695_04;
        if x.is_nan() || x < 0.0 {
            return f32::NAN;
        }
        if x == 0.0 {
            return -f32::INFINITY;
        }
        if x.is_infinite() {
            return f32::INFINITY;
        }
        let bx = x.to_bits();
        let exp = ((bx >> 23) as i32) - 127;
        let mant = f32::from_bits((bx & 0x007F_FFFF) | 0x3F80_0000);
        let u = (mant - 1.0) / (mant + 1.0);
        let u2 = u * u;
        let ln_mant = 2.0
            * u
            * (1.0
                + u2 * (0.333_333_33 + u2 * (0.2 + u2 * (0.142_857_14 + u2 * 0.111_111_11))));
        (exp as f32) + ln_mant * LOG2_E
    }

    impl FloatExt for f32 {
        #[inline]
        fn abs(self) -> f32 {
            f32::from_bits(self.to_bits() & 0x7FFF_FFFF)
        }

        #[inline]
        fn round(self) -> f32 {
            if self >= 0.0 {
                floor_f32(self + 0.5)
            } else {
                -floor_f32(-self + 0.5)
            }
        }

        #[inline]
        fn powf(self, exp: f32) -> f32 {
            if exp == 0.0 {
                return 1.0;
            }
            if self == 0.0 {
                return if exp > 0.0 { 0.0 } else { f32::INFINITY };
            }
            if self < 0.0 {
                let int_exp = self::FloatExt::round(exp);
                if self::FloatExt::abs(exp - int_exp) < 1e-6 {
                    let p = exp2_f32(exp * log2_f32(self::FloatExt::abs(self)));
                    return if (int_exp as i32) % 2 != 0 { -p } else { p };
                }
                return f32::NAN;
            }
            exp2_f32(exp * log2_f32(self))
        }
    }
}

#[cfg(all(not(feature = "std"), not(test)))]
use no_std_math::FloatExt;

pub mod tuning;
pub mod ui_skin;
pub use tuning::TuningTable;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParamId {
    Expression = 0,
    BowPressure = 1,
    BowPosition = 2,
    BowVelocity = 3,
    RosinNoise = 4,
    VibratoDepth = 5,
    VibratoRate = 6,
    BodyResonance = 7,
    BodySize = 8,
    StringDamping = 9,
    Dispersion = 10,
    PortamentoMs = 11,
    RoomMix = 12,
    MasterGain = 13,
}

pub const PARAM_COUNT: usize = 14;

impl ParamId {
    pub const ALL: [ParamId; PARAM_COUNT] = [
        ParamId::Expression,
        ParamId::BowPressure,
        ParamId::BowPosition,
        ParamId::BowVelocity,
        ParamId::RosinNoise,
        ParamId::VibratoDepth,
        ParamId::VibratoRate,
        ParamId::BodyResonance,
        ParamId::BodySize,
        ParamId::StringDamping,
        ParamId::Dispersion,
        ParamId::PortamentoMs,
        ParamId::RoomMix,
        ParamId::MasterGain,
    ];

    #[inline]
    pub fn from_u32(id: u32) -> Option<Self> {
        match id {
            0 => Some(Self::Expression),
            1 => Some(Self::BowPressure),
            2 => Some(Self::BowPosition),
            3 => Some(Self::BowVelocity),
            4 => Some(Self::RosinNoise),
            5 => Some(Self::VibratoDepth),
            6 => Some(Self::VibratoRate),
            7 => Some(Self::BodyResonance),
            8 => Some(Self::BodySize),
            9 => Some(Self::StringDamping),
            10 => Some(Self::Dispersion),
            11 => Some(Self::PortamentoMs),
            12 => Some(Self::RoomMix),
            13 => Some(Self::MasterGain),
            _ => None,
        }
    }

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn desc(self) -> ParamDesc {
        PARAM_DESCS[self as usize]
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ParamDesc {
    pub id: ParamId,
    pub name: &'static str,
    pub module: &'static str,
    pub default_norm: f32,
    pub smooth_ms: f32,
}

pub const PARAM_DESCS: [ParamDesc; PARAM_COUNT] = [
    ParamDesc { id: ParamId::Expression,    name: "Expression (CC11)", module: "Bow",  default_norm: 0.72, smooth_ms: 4.0 },
    ParamDesc { id: ParamId::BowPressure,   name: "Bow Pressure",      module: "Bow",  default_norm: 0.52, smooth_ms: 4.0 },
    ParamDesc { id: ParamId::BowPosition,   name: "Bow Position",      module: "Bow",  default_norm: 0.28, smooth_ms: 12.0 },
    ParamDesc { id: ParamId::BowVelocity,   name: "Bow Velocity",      module: "Bow",  default_norm: 0.65, smooth_ms: 3.5 },
    ParamDesc { id: ParamId::RosinNoise,    name: "Rosin Grit",        module: "Bow",  default_norm: 0.25, smooth_ms: 8.0 },
    ParamDesc { id: ParamId::VibratoDepth,  name: "Vibrato Depth",     module: "Expr", default_norm: 0.22, smooth_ms: 6.0 },
    ParamDesc { id: ParamId::VibratoRate,   name: "Vibrato Rate",      module: "Expr", default_norm: 0.48, smooth_ms: 15.0 },
    ParamDesc { id: ParamId::BodyResonance, name: "Body Mix",          module: "Body", default_norm: 0.85, smooth_ms: 10.0 },
    ParamDesc { id: ParamId::BodySize,      name: "Body Size",         module: "Body", default_norm: 0.50, smooth_ms: 20.0 },
    ParamDesc { id: ParamId::StringDamping, name: "String Damping",    module: "Str",  default_norm: 0.35, smooth_ms: 10.0 },
    ParamDesc { id: ParamId::Dispersion,    name: "Stiffness",         module: "Str",  default_norm: 0.18, smooth_ms: 15.0 },
    ParamDesc { id: ParamId::PortamentoMs,  name: "Portamento",        module: "Expr", default_norm: 0.14, smooth_ms: 10.0 },
    ParamDesc { id: ParamId::RoomMix,       name: "Room Space",        module: "FX",   default_norm: 0.22, smooth_ms: 15.0 },
    ParamDesc { id: ParamId::MasterGain,    name: "Master Gain",       module: "Out",  default_norm: 0.78, smooth_ms: 5.0 },
];

/// Complete normalized parameter bank (`0.0..=1.0` per parameter).
#[derive(Debug, Clone, Copy)]
pub struct ParamValues {
    pub values: [f32; PARAM_COUNT],
}

impl Default for ParamValues {
    fn default() -> Self {
        let mut values = [0.0; PARAM_COUNT];
        let mut i = 0;
        while i < PARAM_COUNT {
            values[i] = PARAM_DESCS[i].default_norm;
            i += 1;
        }
        Self { values }
    }
}

impl ParamValues {
    #[inline]
    pub fn get(&self, id: ParamId) -> f32 {
        self.values[id.index()]
    }

    #[inline]
    pub fn set(&mut self, id: ParamId, norm: f32) {
        self.values[id.index()] = norm.clamp(0.0, 1.0);
    }

    /// Preset: Solo Violin (bright classical Cremonese-style body, expressive bow).
    pub fn solo_violin() -> Self {
        Self::default()
    }

    /// Preset: Solo Cello (larger body scaling, deeper damping, warmer bow pressure).
    pub fn solo_cello() -> Self {
        let mut p = Self::default();
        p.set(ParamId::BodySize, 0.92);
        p.set(ParamId::BowPressure, 0.62);
        p.set(ParamId::BowPosition, 0.34);
        p.set(ParamId::StringDamping, 0.42);
        p.set(ParamId::Dispersion, 0.32);
        p.set(ParamId::VibratoRate, 0.36);
        p
    }

    /// Preset: Sul Ponticello (icy, glassy harmonic-rich bow near bridge).
    pub fn sul_ponticello() -> Self {
        let mut p = Self::default();
        p.set(ParamId::BowPosition, 0.04);
        p.set(ParamId::BowPressure, 0.34);
        p.set(ParamId::RosinNoise, 0.45);
        p.set(ParamId::StringDamping, 0.22);
        p
    }
}

/// Expressive CC/MPE curve remapper (power-law + deadzone).
#[derive(Debug, Clone, Copy)]
pub struct CurveMap {
    pub gamma: f32,
    pub min_out: f32,
    pub max_out: f32,
}

impl Default for CurveMap {
    fn default() -> Self {
        Self {
            gamma: 1.0,
            min_out: 0.0,
            max_out: 1.0,
        }
    }
}

impl CurveMap {
    #[inline]
    pub fn map(&self, x: f32) -> f32 {
        let x = x.clamp(0.0, 1.0);
        let shaped = if (self.gamma - 1.0).abs() < 1e-4 {
            x
        } else {
            x.powf(self.gamma)
        };
        self.min_out + shaped * (self.max_out - self.min_out)
    }
}

/// Sample-accurate audio-block event (zero heap allocation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SympEventKind {
    NoteOn { note: u8, velocity: f32 },
    NoteOff { note: u8 },
    PitchBend { semitones: f32 },
    ControlChange { cc: u8, value: f32 },
    ChannelPressure { pressure: f32 },
    ParamSet { id: ParamId, norm: f32 },
    PolyPressure { note: u8, pressure: f32 },
    NotePitchOffset { note: u8, semitones: f32 },
    NoteTimbre { note: u8, value: f32 },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SympEvent {
    pub sample_offset: u32,
    pub kind: SympEventKind,
}

/// Lock-free telemetry snapshot exported from the audio thread for Moan's Physical State Visualizer.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SympTelemetry {
    pub active: bool,
    pub current_freq_hz: f32,
    pub bow_velocity: f32,
    pub bow_force: f32,
    pub bow_position_beta: f32,
    pub string_velocity_at_bow: f32,
    pub friction_force: f32,
    pub rms_left: f32,
    pub rms_right: f32,
    /// Downsampled snapshot of string velocity along the waveguide for real-time visualization.
    pub string_profile: [f32; 64],
}

impl Default for SympTelemetry {
    fn default() -> Self {
        Self {
            active: false,
            current_freq_hz: 440.0,
            bow_velocity: 0.0,
            bow_force: 0.0,
            bow_position_beta: 0.12,
            string_velocity_at_bow: 0.0,
            friction_force: 0.0,
            rms_left: 0.0,
            rms_right: 0.0,
            string_profile: [0.0; 64],
        }
    }
}

#[inline]
pub fn midi_note_to_hz(note: f32) -> f32 {
    440.0 * 2.0_f32.powf((note - 69.0) / 12.0)
}

/// Static descriptor for a single automatable VST/CLAP parameter on any SYMP instrument.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParamSpec {
    pub id: u32,
    pub name: &'static str,
    pub group: &'static str,
    pub min: f32,
    pub max: f32,
    pub default: f32,
    pub unit: &'static str,
    pub is_stepped: bool,
}

impl ParamSpec {
    pub const fn new(
        id: u32,
        name: &'static str,
        group: &'static str,
        min: f32,
        max: f32,
        default: f32,
        unit: &'static str,
        is_stepped: bool,
    ) -> Self {
        Self { id, name, group, min, max, default, unit, is_stepped }
    }

    #[inline]
    pub fn clamp(&self, v: f32) -> f32 {
        let c = v.clamp(self.min, self.max);
        if self.is_stepped {
            c.round()
        } else {
            c
        }
    }
}

/// Metadata for a factory preset inside a SYMP instrument's preset bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PresetMeta {
    pub index: usize,
    pub name: &'static str,
    pub category: &'static str,
    pub author: &'static str,
}

/// Unified, zero-trademark VST/CLAP instrument contract shared across the entire SYMP suite.
///
/// Every SYMP instrument exposes its complete control surface (`param_specs`, `get_param`,
/// `set_param`), a multi-preset factory bank (`preset_count`, `preset_meta`, `load_preset`),
/// and a hard-real-time, zero-allocation `process()` method.
pub trait SympInstrument {
    /// Stable reverse-DNS / machine identifier (e.g. `"org.symp.wave"`).
    fn instrument_id(&self) -> &'static str;
    /// Clean, trademark-free display name (e.g. `"SYMP Wave"`).
    fn display_name(&self) -> &'static str;
    /// High-level instrument family (`"Synth"`, `"Keys"`, `"Brass"`, `"Winds"`, `"Strings"`, `"Bass"`, `"Drums"`, `"World"`, `"Granular"`, `"Band"`).
    fn category(&self) -> &'static str;
    /// Complete list of automatable VST/CLAP parameters.
    fn param_specs(&self) -> &'static [ParamSpec];
    /// Read current parameter value in its native `[min..=max]` range.
    fn get_param(&self, id: u32) -> f32;
    /// Set parameter value (clamped to `[min..=max]`). Must be zero-allocation and RT-safe.
    fn set_param(&mut self, id: u32, value: f32);
    /// Number of built-in factory presets.
    fn preset_count(&self) -> usize;
    /// Metadata for factory preset `index` (clamped to valid range).
    fn preset_meta(&self, index: usize) -> PresetMeta;
    /// Load factory preset `index` (clamped to valid range). Must be zero-allocation and RT-safe.
    fn load_preset(&mut self, index: usize);
    /// Update sample rate without allocations.
    fn set_sample_rate(&mut self, sr: f32);
    /// Reset all voice/filter/delay state deterministically.
    fn reset(&mut self);
    /// Render one stereo block (`out_l.len() == out_r.len()`). Strict 0-alloc RT contract.
    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]);
}

/// Unified, zero-trademark VST/CLAP stereo audio effect contract shared across SYMP FX & Moan.
pub trait SympEffect {
    /// Stable reverse-DNS identifier (e.g. `"org.symp.fx.gateverb"`).
    fn effect_id(&self) -> &'static str;
    /// Clean, trademark-free display name (e.g. `"SYMP GateVerb"`).
    fn display_name(&self) -> &'static str;
    /// Effect family (`"Reverb"`, `"Modulation"`, `"Spatial"`, `"Dynamics"`, `"Filter"`).
    fn category(&self) -> &'static str;
    /// Complete list of automatable VST/CLAP parameters.
    fn param_specs(&self) -> &'static [ParamSpec];
    /// Read current parameter value in its native `[min..=max]` range.
    fn get_param(&self, id: u32) -> f32;
    /// Set parameter value (clamped to `[min..=max]`). Strict 0-alloc RT contract.
    fn set_param(&mut self, id: u32, value: f32);
    /// Number of built-in factory presets.
    fn preset_count(&self) -> usize;
    /// Metadata for factory preset `index`.
    fn preset_meta(&self, index: usize) -> PresetMeta;
    /// Load factory preset `index`. Strict 0-alloc RT contract.
    fn load_preset(&mut self, index: usize);
    /// Update sample rate without heap allocations.
    fn set_sample_rate(&mut self, sr: f32);
    /// Clear all delay/filter/envelope state deterministically.
    fn reset(&mut self);
    /// Process stereo buffers in-place (`l.len() == r.len()`). Strict 0-alloc RT contract.
    fn process_stereo(&mut self, l: &mut [f32], r: &mut [f32]);
}
