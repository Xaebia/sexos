// SPDX-License-Identifier: GPL-3.0-only
//! Typed register/DAG bytecode instructions, parameter specs, and static
//! program validation for the `#![no_std]` Vibe Forge DSP VM.

use alloc::string::String;
use alloc::vec::Vec;
use moan_core::dsp_math::{ln_f32, exp_f32};

/// Number of general-purpose signal/scratch registers (`0..=15` signal, `16..=31` scratch).
pub const NUM_REGS: usize = 32;
/// Number of automatable parameters exposed per Vibe Forge program.
pub const NUM_PARAMS: usize = 64;
/// Maximum bytecode instructions per program (prevents unbounded execution).
pub const MAX_OPS: usize = 512;
/// Maximum oscillator state slots per VM instance.
pub const MAX_OSCS: usize = 16;
/// Maximum filter state slots per VM instance.
pub const MAX_FILTERS: usize = 16;
/// Maximum envelope state slots per VM instance.
pub const MAX_ENVS: usize = 8;
/// Maximum delay line slots per VM instance.
pub const MAX_DELAYS: usize = 4;
/// Fixed pre-allocated delay capacity (1 second at 192 kHz).
pub const MAX_DELAY_SAMPLES: usize = 192_000;
/// Minimum supported sample rate (Hz).
pub const MIN_SAMPLE_RATE: f32 = 16_000.0;
/// Maximum supported sample rate (Hz).
pub const MAX_SAMPLE_RATE: f32 = 192_000.0;
/// Default per-frame instruction fuel budget.
pub const DEFAULT_FUEL_LIMIT: u32 = 1024;

/// Whether a compiled program behaves as a polyphonic instrument or stereo insert effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "std", derive(serde::Serialize, serde::Deserialize))]
pub enum ForgeKind {
    Instrument,
    Effect,
}

/// Mapping curve from normalized `[0.0, 1.0]` parameter automation to native `[min, max]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "std", derive(serde::Serialize, serde::Deserialize))]
pub enum ParamCurve {
    #[default]
    Linear,
    Exponential,
    Bipolar,
    Logarithmic,
}

/// Metadata describing one of the 64 Vibe Forge parameter slots.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "std", derive(serde::Serialize, serde::Deserialize))]
pub struct ForgeParamSpec {
    pub name: String,
    pub min: f32,
    pub max: f32,
    pub default: f32,
    pub curve: ParamCurve,
    pub unit: String,
}

impl Default for ForgeParamSpec {
    fn default() -> Self {
        Self {
            name: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.0,
            curve: ParamCurve::Linear,
            unit: String::new(),
        }
    }
}

impl ForgeParamSpec {
    /// Creates a new parameter specification.
    pub fn new(
        name: impl Into<String>,
        min: f32,
        max: f32,
        default: f32,
        curve: ParamCurve,
        unit: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            min,
            max,
            default,
            curve,
            unit: unit.into(),
        }
    }

    /// Maps normalized `[0.0, 1.0]` into `[min, max]` according to `self.curve`.
    #[inline]
    pub fn denormalize(&self, norm: f32) -> f32 {
        let t = if norm.is_finite() {
            norm.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let span = self.max - self.min;
        if span <= 0.0 || !span.is_finite() {
            return self.min;
        }
        match self.curve {
            ParamCurve::Linear | ParamCurve::Bipolar => self.min + t * span,
            ParamCurve::Exponential => {
                if self.min > 0.0 && self.max > self.min {
                    let ratio = self.max / self.min;
                    self.min * exp_f32(t * ln_f32(ratio))
                } else {
                    self.min + t * t * span
                }
            }
            ParamCurve::Logarithmic => {
                // Fast-rising then plateauing curve: sqrt-like response
                let shaped = 1.0 - (1.0 - t) * (1.0 - t);
                self.min + shaped * span
            }
        }
    }

    /// Maps native `[min, max]` into normalized `[0.0, 1.0]`.
    #[inline]
    pub fn normalize(&self, value: f32) -> f32 {
        let span = self.max - self.min;
        if span <= 0.0 || !value.is_finite() {
            return 0.0;
        }
        let clamped = value.clamp(self.min, self.max);
        match self.curve {
            ParamCurve::Linear | ParamCurve::Bipolar => ((clamped - self.min) / span).clamp(0.0, 1.0),
            ParamCurve::Exponential => {
                if self.min > 0.0 && self.max > self.min {
                    let num = ln_f32(clamped / self.min);
                    let den = ln_f32(self.max / self.min);
                    if den > 1e-12 {
                        (num / den).clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                } else {
                    let r = ((clamped - self.min) / span).clamp(0.0, 1.0);
                    moan_core::dsp_math::sqrt_f32(r).clamp(0.0, 1.0)
                }
            }
            ParamCurve::Logarithmic => {
                let r = ((clamped - self.min) / span).clamp(0.0, 1.0);
                (1.0 - moan_core::dsp_math::sqrt_f32((1.0 - r).max(0.0))).clamp(0.0, 1.0)
            }
        }
    }
}

/// Compact `Copy` representation of parameter bounds for zero-overhead VM execution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VmParamBounds {
    pub min: f32,
    pub max: f32,
    pub default_norm: f32,
    pub curve: ParamCurve,
}

impl Default for VmParamBounds {
    fn default() -> Self {
        Self {
            min: 0.0,
            max: 1.0,
            default_norm: 0.0,
            curve: ParamCurve::Linear,
        }
    }
}

impl VmParamBounds {
    #[inline]
    pub fn from_spec(spec: &ForgeParamSpec) -> Self {
        Self {
            min: spec.min,
            max: spec.max,
            default_norm: spec.normalize(spec.default),
            curve: spec.curve,
        }
    }

    #[inline]
    pub fn denormalize(&self, norm: f32) -> f32 {
        let t = if norm.is_finite() {
            norm.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let span = self.max - self.min;
        if span <= 0.0 || !span.is_finite() {
            return self.min;
        }
        match self.curve {
            ParamCurve::Linear | ParamCurve::Bipolar => self.min + t * span,
            ParamCurve::Exponential => {
                if self.min > 0.0 && self.max > self.min {
                    self.min * exp_f32(t * ln_f32(self.max / self.min))
                } else {
                    self.min + t * t * span
                }
            }
            ParamCurve::Logarithmic => {
                let shaped = 1.0 - (1.0 - t) * (1.0 - t);
                self.min + shaped * span
            }
        }
    }
}

/// Oscillator waveform mode for [`ForgeOp::Osc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "std", derive(serde::Serialize, serde::Deserialize))]
pub enum OscWaveform {
    Sine,
    Triangle,
    Saw,
    Pulse,
    Noise,
    FmSine,
}

/// Cytomic state-variable filter mode for [`ForgeOp::Svf`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "std", derive(serde::Serialize, serde::Deserialize))]
pub enum ForgeSvfMode {
    Lp12,
    Lp24,
    Bp12,
    Hp12,
    Notch,
}

/// Typed register/DAG bytecode instruction set.
///
/// All jumps are strictly forward (`target_pc > current_pc`), guaranteeing
/// bounded deterministic termination per sample.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "std", derive(serde::Serialize, serde::Deserialize))]
pub enum ForgeOp {
    LoadConst {
        dst: u8,
        value: f32,
    },
    LoadParam {
        dst: u8,
        param: u8,
    },
    LoadInputL {
        dst: u8,
    },
    LoadInputR {
        dst: u8,
    },
    LoadMidiPitchHz {
        dst: u8,
    },
    LoadMidiGate {
        dst: u8,
    },
    LoadMidiVel {
        dst: u8,
    },
    LoadBpmPhase {
        dst: u8,
    },
    Add {
        dst: u8,
        a: u8,
        b: u8,
    },
    Sub {
        dst: u8,
        a: u8,
        b: u8,
    },
    Mul {
        dst: u8,
        a: u8,
        b: u8,
    },
    MulAdd {
        dst: u8,
        a: u8,
        b: u8,
        c: u8,
    },
    Clamp {
        dst: u8,
        src: u8,
        min: f32,
        max: f32,
    },
    Tanh {
        dst: u8,
        src: u8,
    },
    Fold {
        dst: u8,
        src: u8,
        stages: u8,
    },
    Sin {
        dst: u8,
        src: u8,
    },
    Osc {
        dst: u8,
        osc: u8,
        freq_reg: u8,
        mod_reg: u8,
        waveform: OscWaveform,
    },
    Svf {
        dst: u8,
        filter: u8,
        input_reg: u8,
        cutoff_reg: u8,
        q_reg: u8,
        mode: ForgeSvfMode,
    },
    Ladder {
        dst: u8,
        filter: u8,
        input_reg: u8,
        cutoff_reg: u8,
        res_reg: u8,
    },
    Env {
        dst: u8,
        env: u8,
        gate_reg: u8,
        attack_reg: u8,
        decay_reg: u8,
        sustain_reg: u8,
        release_reg: u8,
    },
    DelayRead {
        dst: u8,
        delay: u8,
        time_samples_reg: u8,
    },
    DelayWrite {
        delay: u8,
        input_reg: u8,
    },
    MixOutL {
        src: u8,
    },
    MixOutR {
        src: u8,
    },
    JumpForwardIfGate {
        gate_reg: u8,
        target_pc: u16,
    },
}

/// Named parameter snapshot preset for a Vibe Forge program.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "std", derive(serde::Serialize, serde::Deserialize))]
pub struct ForgePreset {
    pub name: String,
    pub params: Vec<f32>,
}

/// Complete compiled DSP program executed by [`crate::vm::VibeForgeVm`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "std", derive(serde::Serialize, serde::Deserialize))]
pub struct ForgeProgram {
    pub id: String,
    pub name: String,
    pub kind: ForgeKind,
    pub param_meta: Vec<ForgeParamSpec>,
    pub ops: Vec<ForgeOp>,
    pub fuel_limit: u32,
}

impl ForgeProgram {
    /// Returns a 4-bit mask indicating which delay line indices `0..4` are used.
    pub fn delay_usage_mask(&self) -> u8 {
        let mut mask = 0u8;
        for op in &self.ops {
            match *op {
                ForgeOp::DelayRead { delay, .. } | ForgeOp::DelayWrite { delay, .. } => {
                    if (delay as usize) < MAX_DELAYS {
                        mask |= 1u8 << delay;
                    }
                }
                _ => {}
            }
        }
        mask
    }
}

/// Static validation failure returned by [`validate_program`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValidationError {
    ProgramTooLong { len: usize, max: usize },
    TooManyParams { len: usize, max: usize },
    InvalidParamSpec { param: usize },
    InvalidRegister { pc: usize, reg: u8 },
    InvalidParamIndex { pc: usize, param: u8 },
    InvalidOscIndex { pc: usize, osc: u8 },
    InvalidFilterIndex { pc: usize, filter: u8 },
    InvalidEnvIndex { pc: usize, env: u8 },
    InvalidDelayIndex { pc: usize, delay: u8 },
    NonFiniteConstant { pc: usize },
    InvalidClampBounds { pc: usize },
    InvalidFoldStages { pc: usize, stages: u8 },
    BackwardOrOobJump { pc: usize, target: u16, len: usize },
    ZeroFuelLimit,
}

#[inline]
fn check_reg(pc: usize, reg: u8) -> Result<(), ValidationError> {
    if (reg as usize) < NUM_REGS {
        Ok(())
    } else {
        Err(ValidationError::InvalidRegister { pc, reg })
    }
}

/// Statically validates bytecode bounds, register/pool indices, constants,
/// forward-only jumps, and fuel limits before execution or bundle save/load.
pub fn validate_program(program: &ForgeProgram) -> Result<(), ValidationError> {
    if program.fuel_limit == 0 {
        return Err(ValidationError::ZeroFuelLimit);
    }
    if program.ops.len() > MAX_OPS {
        return Err(ValidationError::ProgramTooLong {
            len: program.ops.len(),
            max: MAX_OPS,
        });
    }
    if program.param_meta.len() > NUM_PARAMS {
        return Err(ValidationError::TooManyParams {
            len: program.param_meta.len(),
            max: NUM_PARAMS,
        });
    }
    for (idx, spec) in program.param_meta.iter().enumerate() {
        if !spec.min.is_finite()
            || !spec.max.is_finite()
            || !spec.default.is_finite()
            || spec.min > spec.max
            || spec.default < spec.min
            || spec.default > spec.max
        {
            return Err(ValidationError::InvalidParamSpec { param: idx });
        }
    }

    let len = program.ops.len();
    for (pc, op) in program.ops.iter().enumerate() {
        match *op {
            ForgeOp::LoadConst { dst, value } => {
                check_reg(pc, dst)?;
                if !value.is_finite() {
                    return Err(ValidationError::NonFiniteConstant { pc });
                }
            }
            ForgeOp::LoadParam { dst, param } => {
                check_reg(pc, dst)?;
                if (param as usize) >= NUM_PARAMS {
                    return Err(ValidationError::InvalidParamIndex { pc, param });
                }
            }
            ForgeOp::LoadInputL { dst }
            | ForgeOp::LoadInputR { dst }
            | ForgeOp::LoadMidiPitchHz { dst }
            | ForgeOp::LoadMidiGate { dst }
            | ForgeOp::LoadMidiVel { dst }
            | ForgeOp::LoadBpmPhase { dst } => {
                check_reg(pc, dst)?;
            }
            ForgeOp::Add { dst, a, b } | ForgeOp::Sub { dst, a, b } | ForgeOp::Mul { dst, a, b } => {
                check_reg(pc, dst)?;
                check_reg(pc, a)?;
                check_reg(pc, b)?;
            }
            ForgeOp::MulAdd { dst, a, b, c } => {
                check_reg(pc, dst)?;
                check_reg(pc, a)?;
                check_reg(pc, b)?;
                check_reg(pc, c)?;
            }
            ForgeOp::Clamp { dst, src, min, max } => {
                check_reg(pc, dst)?;
                check_reg(pc, src)?;
                if !min.is_finite() || !max.is_finite() {
                    return Err(ValidationError::NonFiniteConstant { pc });
                }
                if min > max {
                    return Err(ValidationError::InvalidClampBounds { pc });
                }
            }
            ForgeOp::Tanh { dst, src } | ForgeOp::Sin { dst, src } => {
                check_reg(pc, dst)?;
                check_reg(pc, src)?;
            }
            ForgeOp::Fold { dst, src, stages } => {
                check_reg(pc, dst)?;
                check_reg(pc, src)?;
                if stages == 0 || stages > 8 {
                    return Err(ValidationError::InvalidFoldStages { pc, stages });
                }
            }
            ForgeOp::Osc {
                dst,
                osc,
                freq_reg,
                mod_reg,
                ..
            } => {
                check_reg(pc, dst)?;
                check_reg(pc, freq_reg)?;
                check_reg(pc, mod_reg)?;
                if (osc as usize) >= MAX_OSCS {
                    return Err(ValidationError::InvalidOscIndex { pc, osc });
                }
            }
            ForgeOp::Svf {
                dst,
                filter,
                input_reg,
                cutoff_reg,
                q_reg,
                ..
            } => {
                check_reg(pc, dst)?;
                check_reg(pc, input_reg)?;
                check_reg(pc, cutoff_reg)?;
                check_reg(pc, q_reg)?;
                if (filter as usize) >= MAX_FILTERS {
                    return Err(ValidationError::InvalidFilterIndex { pc, filter });
                }
            }
            ForgeOp::Ladder {
                dst,
                filter,
                input_reg,
                cutoff_reg,
                res_reg,
            } => {
                check_reg(pc, dst)?;
                check_reg(pc, input_reg)?;
                check_reg(pc, cutoff_reg)?;
                check_reg(pc, res_reg)?;
                if (filter as usize) >= MAX_FILTERS {
                    return Err(ValidationError::InvalidFilterIndex { pc, filter });
                }
            }
            ForgeOp::Env {
                dst,
                env,
                gate_reg,
                attack_reg,
                decay_reg,
                sustain_reg,
                release_reg,
            } => {
                check_reg(pc, dst)?;
                check_reg(pc, gate_reg)?;
                check_reg(pc, attack_reg)?;
                check_reg(pc, decay_reg)?;
                check_reg(pc, sustain_reg)?;
                check_reg(pc, release_reg)?;
                if (env as usize) >= MAX_ENVS {
                    return Err(ValidationError::InvalidEnvIndex { pc, env });
                }
            }
            ForgeOp::DelayRead {
                dst,
                delay,
                time_samples_reg,
            } => {
                check_reg(pc, dst)?;
                check_reg(pc, time_samples_reg)?;
                if (delay as usize) >= MAX_DELAYS {
                    return Err(ValidationError::InvalidDelayIndex { pc, delay });
                }
            }
            ForgeOp::DelayWrite { delay, input_reg } => {
                check_reg(pc, input_reg)?;
                if (delay as usize) >= MAX_DELAYS {
                    return Err(ValidationError::InvalidDelayIndex { pc, delay });
                }
            }
            ForgeOp::MixOutL { src } | ForgeOp::MixOutR { src } => {
                check_reg(pc, src)?;
            }
            ForgeOp::JumpForwardIfGate {
                gate_reg,
                target_pc,
            } => {
                check_reg(pc, gate_reg)?;
                let target = target_pc as usize;
                if target <= pc || target > len {
                    return Err(ValidationError::BackwardOrOobJump {
                        pc,
                        target: target_pc,
                        len,
                    });
                }
            }
        }
    }
    Ok(())
}
