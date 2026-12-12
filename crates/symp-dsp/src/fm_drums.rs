//! Project SYMP — Studio-Grade 6-Operator FM-6-Class FM Synthesizer (`SympFm6Engine`)
//! & Zero-Sample 8-Channel Physical-Modeling Drum Kit (`SympDrumsEngine`).
//!
//! Strictly adheres to hard real-time & numerical invariants:
//! - Zero external crate dependencies, zero heap allocations inside `process()`
//! - Bit-deterministic (`DetRng` only, fixed seeds)
//! - Sample-rate-invariant envelopes, filters, and delay lines
//! - Clean peak <= 1.0 via `Adaa1Tanh` + `soft_limit`, 0 NaNs/Infs

#[allow(unused_imports)]
use alloc::{boxed::Box, vec, vec::Vec};
#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::TAU;

use symp_model::{midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument};

use crate::primitives::{Adaa1Tanh, CytomicSvf, PlateReverb, SrDcBlocker, SvfMode};
use crate::rng::DetRng;
use crate::space::{soft_limit, FdnSpace};

// ============================================================================
//  PART 1: SympFm6Engine — 6-Operator FM-6-Class FM Synthesizer (8 Voices)
// ============================================================================

const FM_VOICES: usize = 8;
const FM_OPS: usize = 6;
const CHORUS_BUF_LEN: usize = 8192;
const CHORUS_BUF_MASK: usize = CHORUS_BUF_LEN - 1;

/// Classic 6-operator FM operator routing topologies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fm6Algorithm {
    /// Alg 1: Deep 4-op stack (`Op6(fb)->Op5->Op4->Op3`) + 2-op stack (`Op2->Op1`).
    /// Classic FM brass, punchy bass, and expressive leads.
    Alg1,
    /// Alg 5: 3 parallel 2-op stacks (`Op2->Op1`, `Op4->Op3`, `Op6(fb)->Op5`).
    /// Iconic `E.PIANO 1` architecture.
    Alg5,
    /// Alg 7: Dual-modulator carrier (`(Op4 + (Op6(fb)->Op5)) -> Op3`) + (`Op2->Op1`).
    /// Rich metallic bells, mallets, and glassy percussion.
    Alg7,
    /// Alg 32: All 6 operators in parallel as additive carriers (`Op6` retains self-feedback).
    /// Classic additive FM drawbar organ.
    Alg32,
}

/// Per-operator parameters for `SympFm6Engine`.
#[derive(Debug, Clone, Copy)]
pub struct Fm6OpParams {
    /// Coarse frequency ratio (e.g., `0.5`, `1.0`, `2.0`, `14.0`).
    pub coarse: f32,
    /// Fine fractional ratio offset (`ratio = coarse * (1.0 + fine)`).
    pub fine: f32,
    /// Absolute detune in Hz (e.g., `±1.2 Hz` for lush chorusing).
    pub detune_hz: f32,
    /// Normalized operator output level (`0.0..=1.0`).
    pub output_level: f32,
    /// Velocity sensitivity (`0.0` = fixed level, `1.0` = full velocity scaling).
    pub vel_sens: f32,
    /// Global LFO amplitude modulation sensitivity (`0.0..=1.0`).
    pub amp_mod_sens: f32,
    /// FM-6 4-stage envelope rates `[R1, R2, R3, R4]` in `0.0..=1.0` (higher = faster).
    pub rates: [f32; 4],
    /// FM-6 4-stage envelope levels `[L1, L2, L3, L4]` in `0.0..=1.0` (`L3` = sustain, `L4` = release target).
    pub levels: [f32; 4],
}

/// Complete patch specification for `SympFm6Engine`.
#[derive(Debug, Clone, Copy)]
pub struct Fm6Preset {
    pub algorithm: Fm6Algorithm,
    /// Op 1..Op 6 parameters (`ops[0]` = Op 1, `ops[5]` = Op 6).
    pub ops: [Fm6OpParams; FM_OPS],
    /// Op 6 2-sample-averaged self-feedback amount (`0.0..=1.0`).
    pub feedback: f32,
    /// Enable vintage Vintage FM 12-bit DAC quantization on the voice bus.
    pub dac_12bit: bool,
    /// Global LFO frequency in Hz.
    pub lfo_rate_hz: f32,
    /// Global LFO pitch modulation depth in semitones.
    pub lfo_pmd: f32,
    /// Global LFO amplitude modulation depth (`0.0..=1.0`).
    pub lfo_amd: f32,
    /// Stereo chorus wet mix (`0.0..=1.0`).
    pub chorus_mix: f32,
    /// Plate reverb wet mix (`0.0..=1.0`).
    pub plate_mix: f32,
    /// Plate reverb room size (`0.0..=1.0`).
    pub plate_size: f32,
    /// Plate reverb HF damping (`0.0..=1.0`).
    pub plate_damp: f32,
    /// Master output trim.
    pub master_gain: f32,
}

impl Fm6Preset {
    /// Iconic FM-6 `E.PIANO 1` (Algorithm 5: dual warm body stacks + 14:1 crystal tine stack).
    pub fn epiano_1() -> Self {
        Self {
            algorithm: Fm6Algorithm::Alg5,
            ops: [
                // Op 1: Primary warm body carrier
                Fm6OpParams {
                    coarse: 1.0,
                    fine: 0.0,
                    detune_hz: -0.45,
                    output_level: 0.92,
                    vel_sens: 0.45,
                    amp_mod_sens: 0.12,
                    rates: [0.97, 0.42, 0.24, 0.56],
                    levels: [1.0, 0.72, 0.22, 0.0],
                },
                // Op 2: Warm body modulator
                Fm6OpParams {
                    coarse: 1.0,
                    fine: 0.0,
                    detune_hz: 0.0,
                    output_level: 0.34,
                    vel_sens: 0.72,
                    amp_mod_sens: 0.0,
                    rates: [0.96, 0.54, 0.30, 0.58],
                    levels: [1.0, 0.48, 0.14, 0.0],
                },
                // Op 3: Detuned stereo/chorus body carrier
                Fm6OpParams {
                    coarse: 1.0,
                    fine: 0.0,
                    detune_hz: 0.95,
                    output_level: 0.76,
                    vel_sens: 0.50,
                    amp_mod_sens: 0.15,
                    rates: [0.96, 0.38, 0.22, 0.54],
                    levels: [1.0, 0.68, 0.18, 0.0],
                },
                // Op 4: Upper harmonic body modulator
                Fm6OpParams {
                    coarse: 1.0,
                    fine: 0.002,
                    detune_hz: 0.35,
                    output_level: 0.26,
                    vel_sens: 0.80,
                    amp_mod_sens: 0.0,
                    rates: [0.97, 0.62, 0.38, 0.62],
                    levels: [1.0, 0.35, 0.06, 0.0],
                },
                // Op 5: Tine carrier (fundamental bell shimmer)
                Fm6OpParams {
                    coarse: 1.0,
                    fine: 0.0,
                    detune_hz: 0.25,
                    output_level: 0.54,
                    vel_sens: 0.75,
                    amp_mod_sens: 0.08,
                    rates: [0.99, 0.60, 0.36, 0.60],
                    levels: [1.0, 0.42, 0.04, 0.0],
                },
                // Op 6: Iconic 14:1 glass tine modulator with gentle self-feedback
                Fm6OpParams {
                    coarse: 14.0,
                    fine: 0.0,
                    detune_hz: 0.0,
                    output_level: 0.42,
                    vel_sens: 0.92,
                    amp_mod_sens: 0.0,
                    rates: [0.99, 0.76, 0.55, 0.72],
                    levels: [1.0, 0.18, 0.0, 0.0],
                },
            ],
            feedback: 0.28,
            dac_12bit: true,
            lfo_rate_hz: 4.2,
            lfo_pmd: 0.04,
            lfo_amd: 0.10,
            chorus_mix: 0.32,
            plate_mix: 0.26,
            plate_size: 0.64,
            plate_damp: 0.36,
            master_gain: 0.92,
        }
    }

    /// Lush 80s FM-6 FM Brass (Algorithm 1: 4-op blooming brass stack + 2-op fundamental punch).
    pub fn fm_brass() -> Self {
        Self {
            algorithm: Fm6Algorithm::Alg1,
            ops: [
                // Op 1: Punchy fundamental carrier
                Fm6OpParams {
                    coarse: 1.0,
                    fine: 0.0,
                    detune_hz: -0.6,
                    output_level: 0.88,
                    vel_sens: 0.45,
                    amp_mod_sens: 0.08,
                    rates: [0.76, 0.48, 0.30, 0.62],
                    levels: [1.0, 0.86, 0.78, 0.0],
                },
                // Op 2: Warm brass body modulator
                Fm6OpParams {
                    coarse: 1.0,
                    fine: 0.0,
                    detune_hz: 0.4,
                    output_level: 0.46,
                    vel_sens: 0.78,
                    amp_mod_sens: 0.0,
                    rates: [0.70, 0.50, 0.32, 0.64],
                    levels: [1.0, 0.72, 0.52, 0.0],
                },
                // Op 3: Main 4-op brass flare carrier
                Fm6OpParams {
                    coarse: 1.0,
                    fine: 0.003,
                    detune_hz: 1.1,
                    output_level: 0.84,
                    vel_sens: 0.55,
                    amp_mod_sens: 0.10,
                    rates: [0.74, 0.46, 0.28, 0.60],
                    levels: [1.0, 0.88, 0.80, 0.0],
                },
                // Op 4: Brass brightness modulator (blooms on attack)
                Fm6OpParams {
                    coarse: 1.0,
                    fine: 0.0,
                    detune_hz: -0.3,
                    output_level: 0.56,
                    vel_sens: 0.85,
                    amp_mod_sens: 0.0,
                    rates: [0.64, 0.56, 0.34, 0.66],
                    levels: [1.0, 0.62, 0.44, 0.0],
                },
                // Op 5: Upper harmonic bite
                Fm6OpParams {
                    coarse: 2.0,
                    fine: 0.0,
                    detune_hz: 0.2,
                    output_level: 0.34,
                    vel_sens: 0.90,
                    amp_mod_sens: 0.0,
                    rates: [0.68, 0.62, 0.40, 0.68],
                    levels: [1.0, 0.48, 0.28, 0.0],
                },
                // Op 6: Self-feedback sawtooth-like core exciter
                Fm6OpParams {
                    coarse: 1.0,
                    fine: 0.0,
                    detune_hz: 0.0,
                    output_level: 0.42,
                    vel_sens: 0.80,
                    amp_mod_sens: 0.0,
                    rates: [0.72, 0.58, 0.36, 0.65],
                    levels: [1.0, 0.58, 0.38, 0.0],
                },
            ],
            feedback: 0.72,
            dac_12bit: false,
            lfo_rate_hz: 5.4,
            lfo_pmd: 0.09,
            lfo_amd: 0.06,
            chorus_mix: 0.30,
            plate_mix: 0.24,
            plate_size: 0.70,
            plate_damp: 0.34,
            master_gain: 0.88,
        }
    }

    /// Punchy FM `Lately Bass` (Algorithm 1: rubbery percussive 4-op slap + tight 2-op sub).
    pub fn lately_bass() -> Self {
        Self {
            algorithm: Fm6Algorithm::Alg1,
            ops: [
                // Op 1: Solid sub-bass carrier
                Fm6OpParams {
                    coarse: 1.0,
                    fine: 0.0,
                    detune_hz: 0.0,
                    output_level: 0.96,
                    vel_sens: 0.35,
                    amp_mod_sens: 0.0,
                    rates: [0.99, 0.64, 0.44, 0.78],
                    levels: [1.0, 0.80, 0.58, 0.0],
                },
                // Op 2: Tight octave growl modulator
                Fm6OpParams {
                    coarse: 2.0,
                    fine: 0.0,
                    detune_hz: 0.0,
                    output_level: 0.42,
                    vel_sens: 0.82,
                    amp_mod_sens: 0.0,
                    rates: [0.99, 0.78, 0.56, 0.82],
                    levels: [1.0, 0.30, 0.12, 0.0],
                },
                // Op 3: Rubbery metallic slap carrier
                Fm6OpParams {
                    coarse: 1.0,
                    fine: 0.0,
                    detune_hz: 0.35,
                    output_level: 0.80,
                    vel_sens: 0.60,
                    amp_mod_sens: 0.0,
                    rates: [0.99, 0.66, 0.46, 0.80],
                    levels: [1.0, 0.72, 0.35, 0.0],
                },
                // Op 4: Primary bass bark modulator (fast percussive decay)
                Fm6OpParams {
                    coarse: 1.0,
                    fine: 0.0,
                    detune_hz: 0.0,
                    output_level: 0.66,
                    vel_sens: 0.90,
                    amp_mod_sens: 0.0,
                    rates: [0.99, 0.80, 0.62, 0.84],
                    levels: [1.0, 0.24, 0.08, 0.0],
                },
                // Op 5: Metallic slap harmonic
                Fm6OpParams {
                    coarse: 2.0,
                    fine: 0.0,
                    detune_hz: -0.25,
                    output_level: 0.44,
                    vel_sens: 0.92,
                    amp_mod_sens: 0.0,
                    rates: [0.99, 0.84, 0.66, 0.86],
                    levels: [1.0, 0.16, 0.04, 0.0],
                },
                // Op 6: High-feedback transient edge
                Fm6OpParams {
                    coarse: 1.0,
                    fine: 0.0,
                    detune_hz: 0.0,
                    output_level: 0.52,
                    vel_sens: 0.85,
                    amp_mod_sens: 0.0,
                    rates: [0.99, 0.86, 0.68, 0.86],
                    levels: [1.0, 0.20, 0.05, 0.0],
                },
            ],
            feedback: 0.80,
            dac_12bit: true,
            lfo_rate_hz: 2.0,
            lfo_pmd: 0.0,
            lfo_amd: 0.0,
            chorus_mix: 0.08,
            plate_mix: 0.08,
            plate_size: 0.42,
            plate_damp: 0.55,
            master_gain: 0.96,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fm6EnvStage {
    Idle,
    Stage1,
    Stage2,
    Stage3,
    Release,
}

/// Sample-rate-invariant 4-stage FM-6 Rate/Level (`R1..R4`, `L1..L4`) envelope generator.
#[derive(Debug, Clone, Copy)]
struct Fm6Env {
    stage: Fm6EnvStage,
    level: f32,
}

impl Fm6Env {
    const fn new() -> Self {
        Self {
            stage: Fm6EnvStage::Idle,
            level: 0.0,
        }
    }

    fn reset(&mut self) {
        self.stage = Fm6EnvStage::Idle;
        self.level = 0.0;
    }

    fn trigger(&mut self) {
        self.stage = Fm6EnvStage::Stage1;
    }

    fn release(&mut self) {
        if self.stage != Fm6EnvStage::Idle {
            self.stage = Fm6EnvStage::Release;
        }
    }

    #[inline]
    fn rate_to_coeff(rate: f32, sample_rate: f32) -> f32 {
        // Exponential mapping: rate=0.0 -> ~10 s, rate=1.0 -> ~1.2 ms
        let r = rate.clamp(0.0, 1.0);
        let tau = 10.0 * (0.0012 / 10.0_f32).powf(r);
        1.0 - (-1.0 / (tau * sample_rate.max(8000.0))).exp()
    }

    #[inline]
    fn next(&mut self, rates: [f32; 4], levels: [f32; 4], sample_rate: f32) -> f32 {
        match self.stage {
            Fm6EnvStage::Idle => {
                self.level = 0.0;
            }
            Fm6EnvStage::Stage1 => {
                let target = levels[0].clamp(0.0, 1.0);
                let coeff = Self::rate_to_coeff(rates[0], sample_rate);
                if target >= self.level {
                    self.level += ((target + 0.08) - self.level) * coeff;
                    if self.level >= target {
                        self.level = target;
                        self.stage = Fm6EnvStage::Stage2;
                    }
                } else {
                    self.level += (target - self.level) * coeff;
                    if (self.level - target).abs() < 0.002 {
                        self.level = target;
                        self.stage = Fm6EnvStage::Stage2;
                    }
                }
            }
            Fm6EnvStage::Stage2 => {
                let target = levels[1].clamp(0.0, 1.0);
                let coeff = Self::rate_to_coeff(rates[1], sample_rate);
                if target >= self.level {
                    self.level += ((target + 0.05) - self.level) * coeff;
                    if self.level >= target {
                        self.level = target;
                        self.stage = Fm6EnvStage::Stage3;
                    }
                } else {
                    self.level += (target - self.level) * coeff;
                    if (self.level - target).abs() < 0.002 {
                        self.level = target;
                        self.stage = Fm6EnvStage::Stage3;
                    }
                }
            }
            Fm6EnvStage::Stage3 => {
                // Moves to L3 and sustains there until NoteOff
                let target = levels[2].clamp(0.0, 1.0);
                let coeff = Self::rate_to_coeff(rates[2], sample_rate);
                self.level += (target - self.level) * coeff;
            }
            Fm6EnvStage::Release => {
                let target = levels[3].clamp(0.0, 1.0);
                let coeff = Self::rate_to_coeff(rates[3], sample_rate);
                self.level += (target - self.level) * coeff;
                if (self.level - target).abs() < 1e-4 {
                    self.level = target;
                    if target <= 1e-4 {
                        self.level = 0.0;
                        self.stage = Fm6EnvStage::Idle;
                    }
                }
            }
        }
        self.level
    }

    #[inline]
    fn is_idle(&self) -> bool {
        self.stage == Fm6EnvStage::Idle
    }
}

#[derive(Clone, Copy)]
struct Fm6Voice {
    active: bool,
    note: u8,
    velocity: f32,
    age: u64,
    phases: [f32; FM_OPS],
    envs: [Fm6Env; FM_OPS],
    /// 2-sample feedback history for Op 6 (prevents Nyquist chaos).
    op6_fb1: f32,
    op6_fb2: f32,
}

impl Fm6Voice {
    fn new() -> Self {
        Self {
            active: false,
            note: 60,
            velocity: 0.8,
            age: 0,
            phases: [0.0; FM_OPS],
            envs: [Fm6Env::new(); FM_OPS],
            op6_fb1: 0.0,
            op6_fb2: 0.0,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.phases = [0.0; FM_OPS];
        for e in &mut self.envs {
            e.reset();
        }
        self.op6_fb1 = 0.0;
        self.op6_fb2 = 0.0;
    }

    fn note_on(&mut self, note: u8, velocity: f32, age: u64) {
        self.active = true;
        self.note = note;
        self.velocity = velocity.clamp(0.02, 1.0);
        self.age = age;
        // Phase-sync all 6 operators on trigger for crisp, consistent FM-6 attack
        self.phases = [0.0; FM_OPS];
        self.op6_fb1 = 0.0;
        self.op6_fb2 = 0.0;
        for e in &mut self.envs {
            e.trigger();
        }
    }

    fn note_off(&mut self) {
        for e in &mut self.envs {
            e.release();
        }
    }

    #[inline]
    fn carrier_mask(alg: Fm6Algorithm) -> u8 {
        match alg {
            Fm6Algorithm::Alg1 => (1 << 0) | (1 << 2),            // Op 1, Op 3
            Fm6Algorithm::Alg5 => (1 << 0) | (1 << 2) | (1 << 4), // Op 1, Op 3, Op 5
            Fm6Algorithm::Alg7 => (1 << 0) | (1 << 2),            // Op 1, Op 3
            Fm6Algorithm::Alg32 => 0b0011_1111,                   // Op 1..6
        }
    }

    #[inline]
    fn process_sample(
        &mut self,
        preset: &Fm6Preset,
        pitch_bend_semi: f32,
        lfo_val: f32,
        mod_wheel: f32,
        sample_rate: f32,
    ) -> f32 {
        if !self.active {
            return 0.0;
        }

        // Global LFO pitch modulation (PMD + mod wheel)
        let pmd_semi = preset.lfo_pmd + mod_wheel * 0.45;
        let base_midi = self.note as f32 + pitch_bend_semi + lfo_val * pmd_semi;
        let base_hz = midi_note_to_hz(base_midi);

        // Compute per-operator envelopes and effective amplitudes
        let mut amp = [0.0_f32; FM_OPS];
        let mut env_out = [0.0_f32; FM_OPS];
        let lfo_unipolar = 0.5 * (1.0 - lfo_val); // 0..1 attenuation depth like FM-6 AMD

        for op in 0..FM_OPS {
            let p = &preset.ops[op];
            let e = self.envs[op].next(p.rates, p.levels, sample_rate);
            env_out[op] = e;
            let vel_scale = (1.0 - p.vel_sens) + p.vel_sens * self.velocity;
            let amd_att = 1.0 - preset.lfo_amd * p.amp_mod_sens * lfo_unipolar;
            amp[op] = e * p.output_level.clamp(0.0, 1.0) * vel_scale * amd_att.clamp(0.0, 1.0);

            // Advance phase
            let ratio = (p.coarse * (1.0 + p.fine)).max(0.0625);
            let freq = (base_hz * ratio + p.detune_hz).clamp(5.0, sample_rate * 0.46);
            self.phases[op] += freq / sample_rate;
            if self.phases[op] >= 1.0 {
                self.phases[op] -= 1.0;
            }
        }

        // Check if all carrier envelopes have completed
        let cmask = Self::carrier_mask(preset.algorithm);
        let mut any_carrier_alive = false;
        for op in 0..FM_OPS {
            if (cmask & (1 << op)) != 0 && (!self.envs[op].is_idle() || env_out[op] > 1e-4) {
                any_carrier_alive = true;
                break;
            }
        }
        if !any_carrier_alive {
            self.active = false;
            return 0.0;
        }

        // Phase modulation index scaling (radians per unit modulator amplitude)
        const MOD_INDEX_RAD: f32 = 2.65 * TAU * 0.5; // ~8.32 rad max, musical FM-6 range

        // Op 6 with 2-sample averaged self-feedback (prevents Nyquist chaos)
        let fb_rad = preset.feedback.clamp(0.0, 1.0) * 2.15;
        let fb_mod = 0.5 * (self.op6_fb1 + self.op6_fb2) * fb_rad;
        let o6 = (self.phases[5] * TAU + fb_mod).sin() * amp[5];
        self.op6_fb2 = self.op6_fb1;
        self.op6_fb1 = o6;

        // Evaluate operators in algorithm order
        match preset.algorithm {
            Fm6Algorithm::Alg1 => {
                // 4-op stack: Op6 -> Op5 -> Op4 -> Op3 (carrier)
                let o5 = (self.phases[4] * TAU + o6 * MOD_INDEX_RAD).sin() * amp[4];
                let o4 = (self.phases[3] * TAU + o5 * MOD_INDEX_RAD).sin() * amp[3];
                let o3 = (self.phases[2] * TAU + o4 * MOD_INDEX_RAD).sin() * amp[2];
                // 2-op stack: Op2 -> Op1 (carrier)
                let o2 = (self.phases[1] * TAU).sin() * amp[1];
                let o1 = (self.phases[0] * TAU + o2 * MOD_INDEX_RAD).sin() * amp[0];
                (o1 + o3) * 0.52
            }
            Fm6Algorithm::Alg5 => {
                // 3 parallel 2-op stacks: (Op2->Op1), (Op4->Op3), (Op6->Op5)
                let o5 = (self.phases[4] * TAU + o6 * MOD_INDEX_RAD).sin() * amp[4];
                let o4 = (self.phases[3] * TAU).sin() * amp[3];
                let o3 = (self.phases[2] * TAU + o4 * MOD_INDEX_RAD).sin() * amp[2];
                let o2 = (self.phases[1] * TAU).sin() * amp[1];
                let o1 = (self.phases[0] * TAU + o2 * MOD_INDEX_RAD).sin() * amp[0];
                (o1 + o3 + o5) * 0.42
            }
            Fm6Algorithm::Alg7 => {
                // Bell/mallet: (Op4 + (Op6->Op5)) -> Op3, and Op2 -> Op1
                let o5 = (self.phases[4] * TAU + o6 * MOD_INDEX_RAD).sin() * amp[4];
                let o4 = (self.phases[3] * TAU).sin() * amp[3];
                let o3 = (self.phases[2] * TAU + (o4 + o5) * MOD_INDEX_RAD).sin() * amp[2];
                let o2 = (self.phases[1] * TAU).sin() * amp[1];
                let o1 = (self.phases[0] * TAU + o2 * MOD_INDEX_RAD).sin() * amp[0];
                (o1 + o3) * 0.52
            }
            Fm6Algorithm::Alg32 => {
                // 6-op additive organ
                let o5 = (self.phases[4] * TAU).sin() * amp[4];
                let o4 = (self.phases[3] * TAU).sin() * amp[3];
                let o3 = (self.phases[2] * TAU).sin() * amp[2];
                let o2 = (self.phases[1] * TAU).sin() * amp[1];
                let o1 = (self.phases[0] * TAU).sin() * amp[0];
                (o1 + o2 + o3 + o4 + o5 + o6) * 0.28
            }
        }
    }
}

/// Pre-allocated stereo chorus + plate reverb rack for `SympFm6Engine`.
#[derive(Clone)]
struct FmStereoFx {
    sample_rate: f32,
    chorus_l: Vec<f32>,
    chorus_r: Vec<f32>,
    chorus_idx: usize,
    chorus_lfo: f32,
    plate: Box<PlateReverb>,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
    sat_l: Adaa1Tanh,
    sat_r: Adaa1Tanh,
}

impl FmStereoFx {
    fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(8000.0);
        Self {
            sample_rate: sr,
            chorus_l: vec![0.0; CHORUS_BUF_LEN],
            chorus_r: vec![0.0; CHORUS_BUF_LEN],
            chorus_idx: 0,
            chorus_lfo: 0.0,
            plate: Box::new(PlateReverb::new(sr)),
            dc_l: SrDcBlocker::new(sr, 12.0),
            dc_r: SrDcBlocker::new(sr, 12.0),
            sat_l: Adaa1Tanh::new(),
            sat_r: Adaa1Tanh::new(),
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
        self.plate.set_sample_rate(self.sample_rate);
        self.dc_l.set_sample_rate(self.sample_rate, 12.0);
        self.dc_r.set_sample_rate(self.sample_rate, 12.0);
    }

    fn clear(&mut self) {
        self.chorus_l.fill(0.0);
        self.chorus_r.fill(0.0);
        self.chorus_idx = 0;
        self.chorus_lfo = 0.0;
        self.plate.clear();
        self.dc_l.clear();
        self.dc_r.clear();
        self.sat_l.clear();
        self.sat_r.clear();
    }

    #[inline]
    fn read_lin(buf: &[f32], write_idx: usize, delay: f32) -> f32 {
        let d = delay.clamp(1.0, (CHORUS_BUF_LEN - 4) as f32);
        let fl = d.floor();
        let i0 = write_idx.wrapping_sub(fl as usize) & CHORUS_BUF_MASK;
        let i1 = write_idx.wrapping_sub(fl as usize + 1) & CHORUS_BUF_MASK;
        let frac = d - fl;
        buf[i0] + frac * (buf[i1] - buf[i0])
    }

    #[inline]
    fn process(
        &mut self,
        in_l: f32,
        in_r: f32,
        chorus_mix: f32,
        plate_mix: f32,
        plate_size: f32,
        plate_damp: f32,
    ) -> (f32, f32) {
        // 1. Sample-rate-invariant quadrature stereo chorus
        self.chorus_lfo += 0.55 / self.sample_rate;
        if self.chorus_lfo >= 1.0 {
            self.chorus_lfo -= 1.0;
        }
        let s_l = (self.chorus_lfo * TAU).sin();
        let s_r = (self.chorus_lfo * TAU + core::f32::consts::FRAC_PI_2).sin();
        let del_l = (0.0105 + 0.0032 * s_l) * self.sample_rate;
        let del_r = (0.0128 + 0.0032 * s_r) * self.sample_rate;

        self.chorus_l[self.chorus_idx] = in_l;
        self.chorus_r[self.chorus_idx] = in_r;
        let ch_l = Self::read_lin(&self.chorus_l, self.chorus_idx, del_l);
        let ch_r = Self::read_lin(&self.chorus_r, self.chorus_idx, del_r);
        self.chorus_idx = (self.chorus_idx + 1) & CHORUS_BUF_MASK;

        let cm = chorus_mix.clamp(0.0, 1.0);
        let mut l = in_l * (1.0 - 0.32 * cm) + ch_l * cm;
        let mut r = in_r * (1.0 - 0.32 * cm) + ch_r * cm;

        // 2. Modulated Dattorro Plate Reverb
        let pm = plate_mix.clamp(0.0, 1.0);
        let (pl, pr) = self.plate.process(l, r, plate_size, plate_damp);
        l = l * (1.0 - 0.30 * pm) + pl * pm;
        r = r * (1.0 - 0.30 * pm) + pr * pm;

        // 3. DC block + gentle ADAA1 analog polish + safety limiter
        l = self.dc_l.process(l);
        r = self.dc_r.process(r);
        let ol = soft_limit(self.sat_l.process(l * 0.94));
        let or = soft_limit(self.sat_r.process(r * 0.94));
        (ol, or)
    }
}

/// 8-Voice 6-Operator FM-6-Class Digital FM Synthesizer (`SympFm6Engine`).
#[derive(Clone)]
pub struct SympFm6Engine {
    sample_rate: f32,
    preset: Fm6Preset,
    voices: [Fm6Voice; FM_VOICES],
    voice_age: u64,
    lfo_phase: f32,
    pitch_bend_semi: f32,
    mod_wheel: f32,
    fx: FmStereoFx,
}

impl SympFm6Engine {
    pub fn new(sample_rate: f32, preset: Fm6Preset) -> Self {
        let sr = sample_rate.max(8000.0);
        Self {
            sample_rate: sr,
            preset,
            voices: [Fm6Voice::new(); FM_VOICES],
            voice_age: 0,
            lfo_phase: 0.0,
            pitch_bend_semi: 0.0,
            mod_wheel: 0.0,
            fx: FmStereoFx::new(sr),
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
        self.fx.set_sample_rate(self.sample_rate);
    }

    pub fn set_preset(&mut self, preset: Fm6Preset) {
        self.preset = preset;
    }

    pub fn set_dac_12bit(&mut self, enabled: bool) {
        self.preset.dac_12bit = enabled;
    }

    pub fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.voice_age = 0;
        self.lfo_phase = 0.0;
        self.pitch_bend_semi = 0.0;
        self.mod_wheel = 0.0;
        self.fx.clear();
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 0.0 {
                    for v in &mut self.voices {
                        if v.active && v.note == note {
                            v.note_off();
                        }
                    }
                    return;
                }
                self.voice_age += 1;
                let age = self.voice_age;
                let mut slot = 0usize;
                let mut oldest = u64::MAX;
                for (i, v) in self.voices.iter().enumerate() {
                    if !v.active {
                        slot = i;
                        break;
                    }
                    if v.age < oldest {
                        oldest = v.age;
                        slot = i;
                    }
                }
                self.voices[slot].note_on(note, velocity, age);
            }
            SympEventKind::NoteOff { note } => {
                for v in &mut self.voices {
                    if v.active && v.note == note {
                        v.note_off();
                    }
                }
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                if cc == 1 {
                    self.mod_wheel = value.clamp(0.0, 1.0);
                }
            }
            _ => {}
        }
    }

    /// Zero-allocation, sample-accurate polyphonic FM rendering.
    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        if frames == 0 {
            return;
        }
        let mut ev_idx = 0usize;

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            self.lfo_phase += self.preset.lfo_rate_hz.clamp(0.05, 30.0) / self.sample_rate;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }
            let lfo_val = (self.lfo_phase * TAU).sin();

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;
            for (vi, v) in self.voices.iter_mut().enumerate() {
                if !v.active {
                    continue;
                }
                let s = v.process_sample(
                    &self.preset,
                    self.pitch_bend_semi,
                    lfo_val,
                    self.mod_wheel,
                    self.sample_rate,
                );
                // Subtle voice pan spread around center for wide stereo image
                let pan = 0.5 + ((vi as f32 / (FM_VOICES - 1) as f32) - 0.5) * 0.22;
                sum_l += s * (1.0 - pan * 0.5);
                sum_r += s * (0.5 + pan * 0.5);
            }

            let gain = self.preset.master_gain.clamp(0.1, 2.0) * 0.62;
            let mut dl = sum_l * gain;
            let mut dr = sum_r * gain;

            // Optional Vintage FM 12-bit signed DAC quantization (2048 steps per polarity)
            if self.preset.dac_12bit {
                dl = (dl.clamp(-1.5, 1.5) * 2048.0).round() * (1.0 / 2048.0);
                dr = (dr.clamp(-1.5, 1.5) * 2048.0).round() * (1.0 / 2048.0);
            }

            let (ol, or) = self.fx.process(
                dl,
                dr,
                self.preset.chorus_mix,
                self.preset.plate_mix,
                self.preset.plate_size,
                self.preset.plate_damp,
            );
            out_l[i] = ol;
            out_r[i] = or;
        }
    }
}

// ============================================================================
//  PART 2: SympDrumsEngine — Zero-Sample 8-Channel Physical-Modeling Drum Kit
// ============================================================================

/// Circular membrane Bessel J_mn modal frequency ratios (J01, J11, J21, J02).
const BESSEL_RATIOS: [f32; 4] = [1.0, 1.593, 2.135, 2.295];

/// 24 inharmonic B20 bronze modal partials for Hi-Hat: `(freq_hz, rel_gain, rel_decay)`.
/// Includes close beating pairs for authentic metallic shimmer without broadband hiss.
const HAT_MODES_N: usize = 24;
const HAT_BRONZE_MODES: [(f32, f32, f32); HAT_MODES_N] = [
    (1391.0, 0.24, 1.15), (1498.0, 0.22, 1.10), (2113.0, 0.36, 1.05), (2269.0, 0.34, 1.02),
    (2310.0, 0.32, 1.00), (2844.0, 0.44, 0.96), (3357.0, 0.48, 0.94), (3548.0, 0.46, 0.92),
    (3950.0, 0.60, 0.90), (4184.0, 0.68, 0.88), (4220.0, 0.64, 0.86), (4757.0, 0.74, 0.84),
    (5172.0, 0.78, 0.82), (5714.0, 0.84, 0.78), (5875.0, 0.88, 0.76), (5957.0, 0.86, 0.75),
    (6287.0, 0.90, 0.72), (6707.0, 0.95, 0.70), (6890.0, 0.92, 0.68), (7544.0, 0.96, 0.65),
    (8361.0, 1.00, 0.60), (8943.0, 0.92, 0.56), (10240.0, 0.82, 0.50), (11860.0, 0.68, 0.44),
];

/// 32 inharmonic B20 bronze plate partials for Crash Cymbal: `(freq_hz, rel_gain, rel_decay)`.
/// Dense beating doublet clusters create realistic bronze wash & stereo shimmer without hiss.
const CRASH_MODES_N: usize = 32;
const CRASH_BRONZE_MODES: [(f32, f32, f32); CRASH_MODES_N] = [
    (342.0, 0.32, 1.25),  (443.0, 0.38, 1.20),  (518.0, 0.42, 1.15),  (687.0, 0.46, 1.12),
    (743.0, 0.48, 1.10),  (912.0, 0.52, 1.06),  (1029.0, 0.56, 1.04), (1247.0, 0.60, 1.00),
    (1487.0, 0.64, 0.98), (1733.0, 0.68, 0.96), (2113.0, 0.72, 0.94), (2419.0, 0.76, 0.90),
    (2461.0, 0.74, 0.89), (2711.0, 0.78, 0.86), (2971.0, 0.82, 0.84), (3169.0, 0.86, 0.82),
    (3416.0, 0.88, 0.80), (3845.0, 0.90, 0.78), (4053.0, 0.92, 0.76), (4127.0, 0.90, 0.74),
    (4451.0, 0.94, 0.72), (4683.0, 0.92, 0.70), (5102.0, 0.96, 0.68), (5563.0, 0.94, 0.65),
    (6223.0, 0.92, 0.62), (6841.0, 0.88, 0.58), (7321.0, 0.86, 0.56), (7747.0, 0.84, 0.54),
    (7876.0, 0.80, 0.52), (8558.0, 0.76, 0.48), (9640.0, 0.68, 0.44), (11280.0, 0.56, 0.38),
];

/// Complete acoustic kit tuning & mix preset for `SympDrumsEngine`.
#[derive(Debug, Clone, Copy)]
pub struct DrumKitPreset {
    // Kick (36)
    pub kick_f0_hz: f32,
    pub kick_decay_s: f32,
    pub kick_pitch_sweep: f32,
    pub kick_click: f32,
    pub kick_drive: f32,
    // Snare (38)
    pub snare_f0_hz: f32,
    pub snare_body_decay_s: f32,
    pub snare_wire_amount: f32,
    pub snare_wire_decay_s: f32,
    // Clap (39)
    pub clap_tail_s: f32,
    pub clap_tone_hz: f32,
    // Hats (42 / 46)
    pub hat_tune: f32,
    pub closed_hat_decay_s: f32,
    pub open_hat_decay_s: f32,
    // Toms (45 / 48)
    pub lo_tom_hz: f32,
    pub hi_tom_hz: f32,
    pub tom_decay_s: f32,
    // Crash (49)
    pub crash_decay_s: f32,
    pub crash_shimmer: f32,
    // Room FDN + Master Fatness Bus
    pub room_mix: f32,
    pub bus_punch: f32,
    pub bus_sub_weight: f32,
    pub bus_drive: f32,
}

impl DrumKitPreset {
    /// Warm, full-bodied acoustic maple studio drum kit.
    pub fn studio_maple() -> Self {
        Self {
            kick_f0_hz: 54.0,
            kick_decay_s: 0.24,
            kick_pitch_sweep: 2.35,
            kick_click: 0.62,
            kick_drive: 1.45,
            snare_f0_hz: 196.0,
            snare_body_decay_s: 0.135,
            snare_wire_amount: 0.78,
            snare_wire_decay_s: 0.155,
            clap_tail_s: 0.115,
            clap_tone_hz: 1220.0,
            hat_tune: 1.0,
            closed_hat_decay_s: 0.042,
            open_hat_decay_s: 0.38,
            lo_tom_hz: 98.0,
            hi_tom_hz: 152.0,
            tom_decay_s: 0.30,
            crash_decay_s: 1.65,
            crash_shimmer: 0.55,
            room_mix: 0.22,
            bus_punch: 0.38,
            bus_sub_weight: 0.22,
            bus_drive: 1.32,
        }
    }

    /// Dry, snappy, high-impact funk / pocket drum kit.
    pub fn tight_funk() -> Self {
        Self {
            kick_f0_hz: 58.0,
            kick_decay_s: 0.155,
            kick_pitch_sweep: 2.80,
            kick_click: 0.85,
            kick_drive: 1.75,
            snare_f0_hz: 224.0,
            snare_body_decay_s: 0.095,
            snare_wire_amount: 0.86,
            snare_wire_decay_s: 0.105,
            clap_tail_s: 0.075,
            clap_tone_hz: 1380.0,
            hat_tune: 1.08,
            closed_hat_decay_s: 0.026,
            open_hat_decay_s: 0.22,
            lo_tom_hz: 108.0,
            hi_tom_hz: 168.0,
            tom_decay_s: 0.19,
            crash_decay_s: 1.15,
            crash_shimmer: 0.48,
            room_mix: 0.11,
            bus_punch: 0.54,
            bus_sub_weight: 0.18,
            bus_drive: 1.60,
        }
    }
}

#[inline]
fn decay_coeff(tau_s: f32, sample_rate: f32) -> f32 {
    (-1.0 / (tau_s.max(0.0005) * sample_rate.max(8000.0))).exp()
}

/// Channel 1: Physical-Modeling Kick (MIDI 36).
/// 2-mode circular membrane + 2-stage velocity-nonlinear tension pitch glide
/// + crisp 1.4 ms felt/wood beater click + sub body + ADAA1 drive.
#[derive(Clone)]
struct KickVoice {
    active: bool,
    vel: f32,
    phase0: f32,
    phase1: f32,
    sub_phase: f32,
    body_env: f32,
    mode1_env: f32,
    tension_fast: f32,
    tension_slow: f32,
    click_env: f32,
    click_svf: CytomicSvf,
    drive: Adaa1Tanh,
    dc: SrDcBlocker,
}

impl KickVoice {
    fn new(sr: f32) -> Self {
        Self {
            active: false,
            vel: 0.0,
            phase0: 0.0,
            phase1: 0.0,
            sub_phase: 0.0,
            body_env: 0.0,
            mode1_env: 0.0,
            tension_fast: 0.0,
            tension_slow: 0.0,
            click_env: 0.0,
            click_svf: CytomicSvf::new(),
            drive: Adaa1Tanh::new(),
            dc: SrDcBlocker::new(sr, 18.0),
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.dc.set_sample_rate(sr, 18.0);
    }

    fn reset(&mut self) {
        self.active = false;
        self.body_env = 0.0;
        self.mode1_env = 0.0;
        self.tension_fast = 0.0;
        self.tension_slow = 0.0;
        self.click_env = 0.0;
        self.click_svf.clear();
        self.drive.clear();
        self.dc.clear();
    }

    fn trigger(&mut self, velocity: f32) {
        self.active = true;
        self.vel = velocity.clamp(0.05, 1.0);
        // Phase-aligned membrane impact for maximum low-end punch
        self.phase0 = 0.0;
        self.phase1 = 0.0;
        self.sub_phase = 0.0;
        self.body_env = 1.0;
        self.mode1_env = 1.0;
        self.tension_fast = 1.0;
        self.tension_slow = 1.0;
        self.click_env = 1.0;
    }

    #[inline]
    fn process(&mut self, p: &DrumKitPreset, rng: &mut DetRng, sr: f32) -> f32 {
        if !self.active {
            return 0.0;
        }
        // 2-stage velocity-nonlinear tension pitch glide: fast beater deflection (8 ms)
        // + acoustic shell/head settling (26 ms)
        let tension_env = 0.65 * self.tension_fast + 0.35 * self.tension_slow;
        let tension_factor =
            1.0 + p.kick_pitch_sweep * (0.45 + 0.90 * self.vel * self.vel) * tension_env;
        let f0 = (p.kick_f0_hz * tension_factor).clamp(28.0, 440.0);
        let f1 = (f0 * BESSEL_RATIOS[1]).clamp(40.0, 960.0);

        self.phase0 += f0 / sr;
        if self.phase0 >= 1.0 {
            self.phase0 -= 1.0;
        }
        self.phase1 += f1 / sr;
        if self.phase1 >= 1.0 {
            self.phase1 -= 1.0;
        }
        self.sub_phase += p.kick_f0_hz / sr;
        if self.sub_phase >= 1.0 {
            self.sub_phase -= 1.0;
        }

        let m0 = (self.phase0 * TAU).sin() * self.body_env;
        let m1 = (self.phase1 * TAU).sin() * self.mode1_env * (0.22 + 0.14 * self.vel);
        let sub = (self.sub_phase * TAU).sin() * self.body_env * 0.42;

        // Crisp 1.4 ms beater slap transient (noise energy SR-compensated for 48k/96k)
        let sr_comp = (sr / 48_000.0).sqrt();
        let n = rng.next_bipolar() * sr_comp;
        let click_raw = (n * 0.72 + 0.58) * self.click_env;
        let click_hz = (2400.0 + 1600.0 * self.vel).clamp(1800.0, sr * 0.38);
        let click = self.click_svf.process(click_raw, click_hz, 1.35, SvfMode::Bp12, sr)
            * p.kick_click
            * 0.85;

        let raw = (m0 + m1 + sub + click) * self.vel;
        let driven = self.drive.process(raw * p.kick_drive) / p.kick_drive.max(1.0).sqrt();

        self.body_env *= decay_coeff(p.kick_decay_s, sr);
        self.mode1_env *= decay_coeff(p.kick_decay_s * 0.28, sr);
        self.tension_fast *= decay_coeff(0.008, sr);
        self.tension_slow *= decay_coeff(0.026, sr);
        self.click_env *= decay_coeff(0.0014, sr);

        if self.body_env < 1e-4 && self.click_env < 1e-4 {
            self.active = false;
        }
        self.dc.process(driven)
    }
}

/// Channel 2: Physical-Modeling Snare (MIDI 38).
/// 4 Bessel membrane modes + velocity-driven nonlinear stochastic snare-wire rattle + shell crack.
#[derive(Clone)]
struct SnareVoice {
    active: bool,
    vel: f32,
    phases: [f32; 4],
    mode_envs: [f32; 4],
    pitch_env: f32,
    wire_env: f32,
    crack_env: f32,
    head_energy: f32,
    wire_hp: CytomicSvf,
    wire_bp: CytomicSvf,
    crack_bp: CytomicSvf,
    dc: SrDcBlocker,
}

impl SnareVoice {
    fn new(sr: f32) -> Self {
        Self {
            active: false,
            vel: 0.0,
            phases: [0.0; 4],
            mode_envs: [0.0; 4],
            pitch_env: 0.0,
            wire_env: 0.0,
            crack_env: 0.0,
            head_energy: 0.0,
            wire_hp: CytomicSvf::new(),
            wire_bp: CytomicSvf::new(),
            crack_bp: CytomicSvf::new(),
            dc: SrDcBlocker::new(sr, 25.0),
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.dc.set_sample_rate(sr, 25.0);
    }

    fn reset(&mut self) {
        self.active = false;
        self.mode_envs = [0.0; 4];
        self.pitch_env = 0.0;
        self.wire_env = 0.0;
        self.crack_env = 0.0;
        self.head_energy = 0.0;
        self.wire_hp.clear();
        self.wire_bp.clear();
        self.crack_bp.clear();
        self.dc.clear();
    }

    fn trigger(&mut self, velocity: f32) {
        self.active = true;
        self.vel = velocity.clamp(0.05, 1.0);
        self.phases = [0.0; 4];
        self.mode_envs = [1.0, 0.72, 0.50, 0.36];
        self.pitch_env = 1.0;
        self.wire_env = 1.0;
        self.crack_env = 1.0;
        self.head_energy = self.vel;
    }

    #[inline]
    fn process(&mut self, p: &DrumKitPreset, rng: &mut DetRng, sr: f32) -> f32 {
        if !self.active {
            return 0.0;
        }
        let pitch_mult = 1.0 + (0.18 + 0.16 * self.vel) * self.pitch_env;
        let f0 = p.snare_f0_hz * pitch_mult;

        // Velocity-coupled head damping: softer hits leave wires resting closer to resonant head
        let wire_damp = (-0.28 * (1.0 - self.vel)).exp();
        let mode_decays = [
            p.snare_body_decay_s * wire_damp,
            p.snare_body_decay_s * 0.62 * wire_damp,
            p.snare_body_decay_s * 0.42 * wire_damp,
            p.snare_body_decay_s * 0.30 * wire_damp,
        ];
        let mode_gains = [0.62, 0.30, 0.18, 0.14];

        let mut membrane = 0.0_f32;
        for m in 0..4 {
            let fm = (f0 * BESSEL_RATIOS[m]).clamp(60.0, sr * 0.42);
            self.phases[m] += fm / sr;
            if self.phases[m] >= 1.0 {
                self.phases[m] -= 1.0;
            }
            membrane += (self.phases[m] * TAU).sin() * self.mode_envs[m] * mode_gains[m];
            self.mode_envs[m] *= decay_coeff(mode_decays[m], sr);
        }

        // Track head velocity envelope for nonlinear snare-wire rattle
        let e_follow = decay_coeff(0.008, sr);
        self.head_energy = self.head_energy * e_follow + membrane.abs() * (1.0 - e_follow);

        // Nonlinear stochastic snare-wire rattle/buzz driven by head velocity + wire tail
        // (SR-compensated noise bandwidth for 48k/96k invariance)
        let sr_comp = (sr / 48_000.0).sqrt();
        let n1 = rng.next_bipolar() * sr_comp;
        let n2 = rng.next_bipolar();
        let rattle_drive = (self.head_energy * 3.8 + self.wire_env * 0.75).tanh();
        // Nonlinear contact bounce: wires chatter harder above contact threshold
        let chatter = (n1 * (0.55 + 0.45 * n2.abs())) * rattle_drive * self.wire_env;
        let wire_hp = self.wire_hp.process(chatter, 1650.0, 0.85, SvfMode::Hp12, sr);
        let wire_res = self.wire_bp.process(chatter, 5200.0, 1.8, SvfMode::Bp12, sr);
        let wires = (wire_hp * 0.65 + wire_res * 0.55) * p.snare_wire_amount;

        // Crisp 1.3 ms maple/brass shell stick-impact transient
        let crack_in = (rng.next_bipolar() * sr_comp * 0.78 + 0.42) * self.crack_env;
        let crack = self.crack_bp.process(crack_in, 2850.0, 1.5, SvfMode::Bp12, sr) * 0.78;

        self.pitch_env *= decay_coeff(0.011, sr);
        self.wire_env *= decay_coeff(p.snare_wire_decay_s, sr);
        self.crack_env *= decay_coeff(0.0013, sr);

        if self.mode_envs[0] < 1e-4 && self.wire_env < 1e-4 {
            self.active = false;
        }

        self.dc.process((membrane + wires + crack) * self.vel * 0.92)
    }
}

/// Channel 3: 4-Burst Micro-Staggered Handclap (MIDI 39) with room slap.
#[derive(Clone)]
struct ClapVoice {
    active: bool,
    vel: f32,
    elapsed_s: f32,
    tail_env: f32,
    bp: CytomicSvf,
    air_hp: CytomicSvf,
}

impl ClapVoice {
    fn new() -> Self {
        Self {
            active: false,
            vel: 0.0,
            elapsed_s: 0.0,
            tail_env: 0.0,
            bp: CytomicSvf::new(),
            air_hp: CytomicSvf::new(),
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.elapsed_s = 0.0;
        self.tail_env = 0.0;
        self.bp.clear();
        self.air_hp.clear();
    }

    fn trigger(&mut self, velocity: f32) {
        self.active = true;
        self.vel = velocity.clamp(0.05, 1.0);
        self.elapsed_s = 0.0;
        self.tail_env = 1.0;
    }

    #[inline]
    fn process(&mut self, p: &DrumKitPreset, rng: &mut DetRng, sr: f32) -> f32 {
        if !self.active {
            return 0.0;
        }
        // 4 micro-staggered handclap bursts (0 ms, 10.5 ms, 21.0 ms, 32.5 ms)
        const BURST_STARTS_S: [f32; 4] = [0.0, 0.0105, 0.0210, 0.0325];
        const BURST_GAINS: [f32; 4] = [0.85, 0.78, 0.92, 1.0];

        let mut env = 0.0_f32;
        for b in 0..4 {
            let dt = self.elapsed_s - BURST_STARTS_S[b];
            if dt >= 0.0 {
                let tau = if b < 3 { 0.0065 } else { 0.014 };
                env += (-dt / tau).exp() * BURST_GAINS[b];
            }
        }
        // Room slap tail starting on the 4th burst
        if self.elapsed_s >= BURST_STARTS_S[3] {
            env += self.tail_env * 0.42;
            self.tail_env *= decay_coeff(p.clap_tail_s, sr);
        }

        let sr_comp = (sr / 48_000.0).sqrt();
        let n = rng.next_bipolar() * sr_comp * env.min(1.35);
        let body = self.bp.process(n, p.clap_tone_hz, 2.2, SvfMode::Bp12, sr);
        let air = self.air_hp.process(n, 3200.0, 0.8, SvfMode::Hp12, sr) * 0.28;

        self.elapsed_s += 1.0 / sr;
        if self.elapsed_s > 0.05 && self.tail_env < 1e-4 {
            self.active = false;
        }

        (body * 1.15 + air) * self.vel * 0.78
    }
}

/// Channels 4 & 5: B20 Bronze Modal Hi-Hat (Closed 42 / Open 46) with smooth choke group.
/// 24 inharmonic bronze modal partials (coupled-form complex phasors with beating pairs)
/// + crisp 1.2 ms stick-tip impact texture (zero sustained broadband hiss).
#[derive(Clone)]
struct HiHatVoice {
    active: bool,
    vel: f32,
    is_open: bool,
    re: [f32; HAT_MODES_N],
    im: [f32; HAT_MODES_N],
    c: [f32; HAT_MODES_N],
    s: [f32; HAT_MODES_N],
    gains: [f32; HAT_MODES_N],
    stick_env: f32,
    choke_gain: f32,
    choking: bool,
    stick_bp: CytomicSvf,
    out_hp: CytomicSvf,
    cached_tune: f32,
    cached_decay: f32,
    cached_sr: f32,
}

impl HiHatVoice {
    fn new(is_open: bool) -> Self {
        Self {
            active: false,
            vel: 0.0,
            is_open,
            re: [0.0; HAT_MODES_N],
            im: [0.0; HAT_MODES_N],
            c: [0.0; HAT_MODES_N],
            s: [0.0; HAT_MODES_N],
            gains: [0.0; HAT_MODES_N],
            stick_env: 0.0,
            choke_gain: 1.0,
            choking: false,
            stick_bp: CytomicSvf::new(),
            out_hp: CytomicSvf::new(),
            cached_tune: -1.0,
            cached_decay: -1.0,
            cached_sr: -1.0,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.re = [0.0; HAT_MODES_N];
        self.im = [0.0; HAT_MODES_N];
        self.stick_env = 0.0;
        self.choke_gain = 1.0;
        self.choking = false;
        self.stick_bp.clear();
        self.out_hp.clear();
    }

    fn update_modes(&mut self, tune: f32, decay_s: f32, sr: f32) {
        if (tune - self.cached_tune).abs() < 1e-4
            && (decay_s - self.cached_decay).abs() < 1e-4
            && (sr - self.cached_sr).abs() < 1.0
        {
            return;
        }
        self.cached_tune = tune;
        self.cached_decay = decay_s;
        self.cached_sr = sr;

        let nyq = sr * 0.45;
        for i in 0..HAT_MODES_N {
            let (base_hz, rel_gain, rel_dec) = HAT_BRONZE_MODES[i];
            let f = base_hz * tune;
            if f >= nyq {
                self.c[i] = 0.0;
                self.s[i] = 0.0;
                self.gains[i] = 0.0;
            } else {
                let tau = (decay_s * rel_dec).max(0.006);
                let r = (-1.0 / (tau * sr)).exp();
                let (sn, cs) = (TAU * f / sr).sin_cos();
                self.c[i] = r * cs;
                self.s[i] = r * sn;
                self.gains[i] = rel_gain;
            }
        }
    }

    fn trigger(&mut self, velocity: f32) {
        self.active = true;
        self.vel = velocity.clamp(0.05, 1.0);
        self.stick_env = 1.0;
        self.choke_gain = 1.0;
        self.choking = false;
        // Strike all 24 bronze partials coherently with deterministic inharmonic initial phases
        // (velocity brightens upper bronze partials naturally)
        let bright = 0.55 + 0.45 * self.vel;
        for i in 0..HAT_MODES_N {
            let phase = (i as f32 * 1.618_034).fract() * TAU;
            let (sn, cs) = phase.sin_cos();
            let hi_weight = 0.65 + 0.35 * (i as f32 / (HAT_MODES_N - 1) as f32) * bright;
            let impulse = self.vel * hi_weight;
            // Add momentum to ringing bronze plate rather than hard-resetting
            self.re[i] = (self.re[i] * 0.25 + cs * impulse).clamp(-2.5, 2.5);
            self.im[i] = (self.im[i] * 0.25 + sn * impulse).clamp(-2.5, 2.5);
        }
    }

    fn choke(&mut self) {
        if self.active {
            self.choking = true;
        }
    }

    #[inline]
    fn process(&mut self, p: &DrumKitPreset, rng: &mut DetRng, sr: f32) -> f32 {
        if !self.active {
            return 0.0;
        }

        let decay_s = if self.is_open {
            p.open_hat_decay_s
        } else {
            p.closed_hat_decay_s
        };
        self.update_modes(p.hat_tune, decay_s, sr);

        let mut modal_sum = 0.0_f32;
        let mut energy = 0.0_f32;
        for i in 0..HAT_MODES_N {
            let re = self.re[i];
            let im = self.im[i];
            let nr = self.c[i] * re - self.s[i] * im;
            let ni = self.s[i] * re + self.c[i] * im;
            self.re[i] = nr;
            self.im[i] = ni;
            modal_sum += ni * self.gains[i];
            energy += nr * nr + ni * ni;
        }
        // Subtle bronze intermodulation shimmer on hard open hits
        let m = (modal_sum * 0.14).clamp(-1.2, 1.2);
        let bronze = m + 0.22 * m * m * m;
        let bronze_clean = self.out_hp.process(bronze, 2400.0, 0.75, SvfMode::Hp12, sr);

        // Crisp 1.2 ms stick-tip wood-on-bronze impact texture (strictly transient)
        let stick = if self.stick_env > 1e-4 {
            let sr_comp = (sr / 48_000.0).sqrt();
            let raw = (rng.next_bipolar() * sr_comp * 0.75 + 0.35) * self.stick_env * self.vel;
            self.stick_env *= decay_coeff(0.0012, sr);
            self.stick_bp.process(raw, 6400.0, 1.6, SvfMode::Bp12, sr) * 0.52
        } else {
            0.0
        };

        let sig = (bronze_clean * 0.82 + stick) * self.choke_gain;

        if self.choking {
            // Smooth 4 ms choke ramp prevents any discontinuity click
            self.choke_gain *= decay_coeff(0.004, sr);
            if self.choke_gain < 1e-4 {
                self.active = false;
                self.re = [0.0; HAT_MODES_N];
                self.im = [0.0; HAT_MODES_N];
            }
        }
        if energy < 1e-8 && self.stick_env < 1e-4 {
            self.active = false;
        }

        sig * 0.72
    }
}

/// Channels 6 & 7: Physical-Modeling Toms (Lo Tom 45 / Hi Tom 48).
/// 4 Bessel membrane modes + 2-stage nonlinear tension pitch drop + crisp 1.5 ms stick transient + maple shell resonance.
#[derive(Clone)]
struct TomVoice {
    active: bool,
    vel: f32,
    is_hi: bool,
    phases: [f32; 4],
    mode_envs: [f32; 4],
    swoop_fast: f32,
    swoop_slow: f32,
    attack_env: f32,
    stick_bp: CytomicSvf,
    shell_bp: CytomicSvf,
    dc: SrDcBlocker,
}

impl TomVoice {
    fn new(sr: f32, is_hi: bool) -> Self {
        Self {
            active: false,
            vel: 0.0,
            is_hi,
            phases: [0.0; 4],
            mode_envs: [0.0; 4],
            swoop_fast: 0.0,
            swoop_slow: 0.0,
            attack_env: 0.0,
            stick_bp: CytomicSvf::new(),
            shell_bp: CytomicSvf::new(),
            dc: SrDcBlocker::new(sr, 20.0),
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.dc.set_sample_rate(sr, 20.0);
    }

    fn reset(&mut self) {
        self.active = false;
        self.mode_envs = [0.0; 4];
        self.swoop_fast = 0.0;
        self.swoop_slow = 0.0;
        self.attack_env = 0.0;
        self.stick_bp.clear();
        self.shell_bp.clear();
        self.dc.clear();
    }

    fn trigger(&mut self, velocity: f32) {
        self.active = true;
        self.vel = velocity.clamp(0.05, 1.0);
        self.phases = [0.0; 4];
        // Velocity brightens upper Bessel membrane modes
        let b = 0.55 + 0.45 * self.vel;
        self.mode_envs = [1.0, 0.55 * b, 0.36 * b, 0.24 * b];
        self.swoop_fast = 1.0;
        self.swoop_slow = 1.0;
        self.attack_env = 1.0;
    }

    #[inline]
    fn process(&mut self, p: &DrumKitPreset, rng: &mut DetRng, sr: f32) -> f32 {
        if !self.active {
            return 0.0;
        }
        let base_f0 = if self.is_hi { p.hi_tom_hz } else { p.lo_tom_hz };
        // Realistic 2-stage tom pitch-drop: fast stick deflection (11 ms) + acoustic head settle (40 ms)
        let swoop_env = 0.60 * self.swoop_fast + 0.40 * self.swoop_slow;
        let swoop = 1.0 + (0.32 + 0.50 * self.vel * self.vel) * swoop_env;
        let f0 = base_f0 * swoop;

        let decays = [
            p.tom_decay_s,
            p.tom_decay_s * 0.58,
            p.tom_decay_s * 0.36,
            p.tom_decay_s * 0.24,
        ];
        let gains = [0.72, 0.26, 0.14, 0.09];

        let mut membrane = 0.0_f32;
        for m in 0..4 {
            let fm = (f0 * BESSEL_RATIOS[m]).clamp(40.0, sr * 0.42);
            self.phases[m] += fm / sr;
            if self.phases[m] >= 1.0 {
                self.phases[m] -= 1.0;
            }
            membrane += (self.phases[m] * TAU).sin() * self.mode_envs[m] * gains[m];
            self.mode_envs[m] *= decay_coeff(decays[m], sr);
        }

        // Crisp 1.5 ms stick-tip impact + maple shell resonant body
        let sr_comp = (sr / 48_000.0).sqrt();
        let stick_raw = (rng.next_bipolar() * sr_comp * 0.72 + 0.40) * self.attack_env;
        let stick_hz = if self.is_hi { 2650.0 } else { 1950.0 };
        let stick = self.stick_bp.process(stick_raw, stick_hz, 1.5, SvfMode::Bp12, sr) * 0.48;
        let shell = self.shell_bp.process(
            membrane + stick * 0.5,
            (base_f0 * 2.35).clamp(120.0, 1200.0),
            4.2,
            SvfMode::Bp12,
            sr,
        );

        self.swoop_fast *= decay_coeff(0.011, sr);
        self.swoop_slow *= decay_coeff(0.040, sr);
        self.attack_env *= decay_coeff(0.0015, sr);

        if self.mode_envs[0] < 1e-4 && self.attack_env < 1e-4 {
            self.active = false;
        }

        self.dc.process((membrane + shell * 0.38 + stick) * self.vel * 0.90)
    }
}

/// Channel 8: Physical-Modeling B20 Bronze Crash Cymbal (MIDI 49).
/// 32 inharmonic bronze plate partials (coupled-form complex phasors with close beating pairs)
/// + cubic nonlinear shimmer bloom + crisp 1.5 ms stick-tip impact (zero sustained hiss).
#[derive(Clone)]
struct CrashVoice {
    active: bool,
    vel: f32,
    re: [f32; CRASH_MODES_N],
    im: [f32; CRASH_MODES_N],
    c: [f32; CRASH_MODES_N],
    s: [f32; CRASH_MODES_N],
    gains: [f32; CRASH_MODES_N],
    bloom_env: f32,
    bloom_target: f32,
    stick_env: f32,
    stick_bp: CytomicSvf,
    hp_l: CytomicSvf,
    hp_r: CytomicSvf,
    cached_tune: f32,
    cached_decay: f32,
    cached_sr: f32,
}

impl CrashVoice {
    fn new() -> Self {
        Self {
            active: false,
            vel: 0.0,
            re: [0.0; CRASH_MODES_N],
            im: [0.0; CRASH_MODES_N],
            c: [0.0; CRASH_MODES_N],
            s: [0.0; CRASH_MODES_N],
            gains: [0.0; CRASH_MODES_N],
            bloom_env: 0.0,
            bloom_target: 0.0,
            stick_env: 0.0,
            stick_bp: CytomicSvf::new(),
            hp_l: CytomicSvf::new(),
            hp_r: CytomicSvf::new(),
            cached_tune: -1.0,
            cached_decay: -1.0,
            cached_sr: -1.0,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.re = [0.0; CRASH_MODES_N];
        self.im = [0.0; CRASH_MODES_N];
        self.bloom_env = 0.0;
        self.bloom_target = 0.0;
        self.stick_env = 0.0;
        self.stick_bp.clear();
        self.hp_l.clear();
        self.hp_r.clear();
    }

    fn update_modes(&mut self, tune: f32, decay_s: f32, sr: f32) {
        if (tune - self.cached_tune).abs() < 1e-4
            && (decay_s - self.cached_decay).abs() < 1e-4
            && (sr - self.cached_sr).abs() < 1.0
        {
            return;
        }
        self.cached_tune = tune;
        self.cached_decay = decay_s;
        self.cached_sr = sr;

        let nyq = sr * 0.45;
        for i in 0..CRASH_MODES_N {
            let (base_hz, rel_gain, rel_dec) = CRASH_BRONZE_MODES[i];
            let f = base_hz * tune;
            if f >= nyq {
                self.c[i] = 0.0;
                self.s[i] = 0.0;
                self.gains[i] = 0.0;
            } else {
                // Frequency-dependent bronze damping: upper partials decay faster than lower plate modes
                let tau = (decay_s * rel_dec).max(0.05);
                let r = (-1.0 / (tau * sr)).exp();
                let (sn, cs) = (TAU * f / sr).sin_cos();
                self.c[i] = r * cs;
                self.s[i] = r * sn;
                self.gains[i] = rel_gain;
            }
        }
    }

    fn trigger(&mut self, velocity: f32) {
        self.active = true;
        self.vel = velocity.clamp(0.05, 1.0);
        self.bloom_env = 0.0;
        self.bloom_target = 1.0;
        self.stick_env = 1.0;
        let bright = 0.50 + 0.50 * self.vel;
        for i in 0..CRASH_MODES_N {
            let phase = (i as f32 * 0.754_877_7).fract() * TAU;
            let (sn, cs) = phase.sin_cos();
            let hi_weight = 0.60 + 0.40 * (i as f32 / (CRASH_MODES_N - 1) as f32) * bright;
            let impulse = self.vel * hi_weight;
            // Accumulate into still-ringing bronze plate for realistic crash swells
            self.re[i] = (self.re[i] * 0.45 + cs * impulse).clamp(-2.5, 2.5);
            self.im[i] = (self.im[i] * 0.45 + sn * impulse).clamp(-2.5, 2.5);
        }
    }

    #[inline]
    fn process(&mut self, p: &DrumKitPreset, rng: &mut DetRng, sr: f32) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }

        self.update_modes(p.hat_tune, p.crash_decay_s, sr);

        // Smooth shimmer bloom (rises over ~18 ms as cymbal plate modes couple nonlinearly)
        let bloom_a = 1.0 - decay_coeff(0.018, sr);
        self.bloom_env += (self.bloom_target - self.bloom_env) * bloom_a;
        self.bloom_target *= decay_coeff(p.crash_decay_s * 0.65, sr);

        let mut modal_l = 0.0_f32;
        let mut modal_r = 0.0_f32;
        let mut energy = 0.0_f32;
        for i in 0..CRASH_MODES_N {
            let re = self.re[i];
            let im = self.im[i];
            let nr = self.c[i] * re - self.s[i] * im;
            let ni = self.s[i] * re + self.c[i] * im;
            self.re[i] = nr;
            self.im[i] = ni;
            energy += nr * nr + ni * ni;

            let v = ni * self.gains[i];
            let sign = if (i & 2) == 0 { 1.0 } else { -1.0 };
            if (i & 1) == 0 {
                modal_l += v;
                modal_r += v * 0.68 * sign;
            } else {
                modal_r += v;
                modal_l += v * 0.68 * sign;
            }
        }
        modal_l *= 0.11;
        modal_r *= 0.11;

        // Cubic nonlinear shimmer bloom: x + k * x^3 transfers energy to sparkling upper bronze partials
        let k = p.crash_shimmer.clamp(0.0, 1.0) * 1.65 * self.bloom_env;
        let cl = modal_l.clamp(-1.0, 1.0);
        let cr = modal_r.clamp(-1.0, 1.0);
        let nl_l = cl + k * cl * cl * cl;
        let nl_r = cr + k * cr * cr * cr;

        // Crisp 1.5 ms stick-tip impact click (strictly transient — zero sustained white noise hiss)
        let stick = if self.stick_env > 1e-4 {
            let sr_comp = (sr / 48_000.0).sqrt();
            let raw = (rng.next_bipolar() * sr_comp * 0.72 + 0.35) * self.stick_env * self.vel;
            self.stick_env *= decay_coeff(0.0015, sr);
            self.stick_bp.process(raw, 4800.0, 1.5, SvfMode::Bp12, sr) * 0.45
        } else {
            0.0
        };

        let out_l = self.hp_l.process(nl_l, 1800.0, 0.75, SvfMode::Hp12, sr) * 0.68 + stick * 0.9;
        let out_r = self.hp_r.process(nl_r, 1950.0, 0.75, SvfMode::Hp12, sr) * 0.68 + stick * 1.1;

        if energy < 1e-8 && self.stick_env < 1e-4 {
            self.active = false;
        }
        (out_l, out_r)
    }
}

/// Zero-Sample 8-Channel Physical-Modeling Drum Kit (`SympDrumsEngine`).
/// Includes 8-channel acoustic room FDN (`FdnSpace`) and Master Fatness Bus.
#[derive(Clone)]
pub struct SympDrumsEngine {
    sample_rate: f32,
    preset: DrumKitPreset,
    rng: DetRng,
    kick: KickVoice,
    snare: SnareVoice,
    clap: ClapVoice,
    closed_hat: HiHatVoice,
    open_hat: HiHatVoice,
    lo_tom: TomVoice,
    hi_tom: TomVoice,
    crash: CrashVoice,
    // 8-channel acoustic room FDN
    room_fdn: Box<FdnSpace>,
    room_hp: CytomicSvf,
    master_gain: f32,
    // Master Fatness Bus (transient punch, sub weight, ADAA1 tape glue, DC block)
    env_fast: f32,
    env_slow: f32,
    sub_lp_l: CytomicSvf,
    sub_lp_r: CytomicSvf,
    tape_l: Adaa1Tanh,
    tape_r: Adaa1Tanh,
    dc_l: SrDcBlocker,
    dc_r: SrDcBlocker,
}

impl SympDrumsEngine {
    pub fn new(sample_rate: f32, preset: DrumKitPreset) -> Self {
        let sr = sample_rate.max(8000.0);
        Self {
            sample_rate: sr,
            preset,
            rng: DetRng::new(0x4452_554D_5853_594D),
            kick: KickVoice::new(sr),
            snare: SnareVoice::new(sr),
            clap: ClapVoice::new(),
            closed_hat: HiHatVoice::new(false),
            open_hat: HiHatVoice::new(true),
            lo_tom: TomVoice::new(sr, false),
            hi_tom: TomVoice::new(sr, true),
            crash: CrashVoice::new(),
            room_fdn: Box::new(FdnSpace::new(sr)),
            room_hp: CytomicSvf::new(),
            master_gain: 0.90,
            env_fast: 0.0,
            env_slow: 0.0,
            sub_lp_l: CytomicSvf::new(),
            sub_lp_r: CytomicSvf::new(),
            tape_l: Adaa1Tanh::new(),
            tape_r: Adaa1Tanh::new(),
            dc_l: SrDcBlocker::new(sr, 16.0),
            dc_r: SrDcBlocker::new(sr, 16.0),
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = sample_rate.max(8000.0);
        self.kick.set_sample_rate(self.sample_rate);
        self.snare.set_sample_rate(self.sample_rate);
        self.lo_tom.set_sample_rate(self.sample_rate);
        self.hi_tom.set_sample_rate(self.sample_rate);
        self.room_fdn.set_sample_rate(self.sample_rate);
        self.dc_l.set_sample_rate(self.sample_rate, 16.0);
        self.dc_r.set_sample_rate(self.sample_rate, 16.0);
    }

    pub fn set_preset(&mut self, preset: DrumKitPreset) {
        self.preset = preset;
    }

    pub fn reset(&mut self) {
        self.rng = DetRng::new(0x4452_554D_5853_594D);
        self.kick.reset();
        self.snare.reset();
        self.clap.reset();
        self.closed_hat.reset();
        self.open_hat.reset();
        self.lo_tom.reset();
        self.hi_tom.reset();
        self.crash.reset();
        self.room_fdn.clear();
        self.room_hp.clear();
        self.env_fast = 0.0;
        self.env_slow = 0.0;
        self.sub_lp_l.clear();
        self.sub_lp_r.clear();
        self.tape_l.clear();
        self.tape_r.clear();
        self.dc_l.clear();
        self.dc_r.clear();
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        if let SympEventKind::NoteOn { note, velocity } = kind {
            if velocity <= 0.0 {
                return;
            }
            match note {
                35 | 36 => self.kick.trigger(velocity),
                38 | 40 => self.snare.trigger(velocity),
                39 => self.clap.trigger(velocity),
                42 | 44 => {
                    // Closed Hi-Hat chokes Open Hi-Hat smoothly
                    self.open_hat.choke();
                    self.closed_hat.trigger(velocity);
                }
                46 => self.open_hat.trigger(velocity),
                41 | 43 | 45 => self.lo_tom.trigger(velocity),
                47 | 48 | 50 => self.hi_tom.trigger(velocity),
                49 | 51 | 52 | 55 | 57 => self.crash.trigger(velocity),
                _ => {}
            }
        }
    }

    /// Zero-allocation, sample-accurate physical-modeling drum kit rendering.
    pub fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        if frames == 0 {
            return;
        }
        let mut ev_idx = 0usize;
        let sr = self.sample_rate;
        let fast_a = decay_coeff(0.0022, sr);
        let slow_a = decay_coeff(0.028, sr);

        for i in 0..frames {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let kick = self.kick.process(&self.preset, &mut self.rng, sr);
            let snare = self.snare.process(&self.preset, &mut self.rng, sr);
            let clap = self.clap.process(&self.preset, &mut self.rng, sr);
            let ch = self.closed_hat.process(&self.preset, &mut self.rng, sr);
            let oh = self.open_hat.process(&self.preset, &mut self.rng, sr);
            let ltom = self.lo_tom.process(&self.preset, &mut self.rng, sr);
            let htom = self.hi_tom.process(&self.preset, &mut self.rng, sr);
            let (crash_l, crash_r) = self.crash.process(&self.preset, &mut self.rng, sr);

            // Stereo kit panning (realistic drummer/overhead perspective)
            let dry_l = kick * 0.95
                + snare * 0.88
                + clap * 0.72
                + (ch + oh) * 0.84
                + htom * 0.80
                + ltom * 0.56
                + crash_l;
            let dry_r = kick * 0.95
                + snare * 0.82
                + clap * 0.78
                + (ch + oh) * 0.62
                + htom * 0.54
                + ltom * 0.82
                + crash_r;

            // 8-channel acoustic room FDN send (HPF keeps low end tight and punchy)
            let room_send_raw = kick * 0.25
                + snare * 0.85
                + clap * 0.90
                + (ch + oh) * 0.35
                + (ltom + htom) * 0.70
                + (crash_l + crash_r) * 0.45;
            let room_send = self.room_hp.process(room_send_raw, 160.0, 0.707, SvfMode::Hp12, sr);
            let (room_l, room_r) = self.room_fdn.process(room_send);

            let rm = self.preset.room_mix.clamp(0.0, 1.0);
            let mut l = dry_l + room_l * rm;
            let mut r = dry_r + room_r * rm;

            // Master Fatness Bus:
            // 1. Transient punch (fast vs slow envelope delta boosts attack snap)
            let level = 0.5 * (l.abs() + r.abs());
            self.env_fast = self.env_fast * fast_a + level * (1.0 - fast_a);
            self.env_slow = self.env_slow * slow_a + level * (1.0 - slow_a);
            let transient_boost = 1.0 + (self.env_fast - self.env_slow).max(0.0) * self.preset.bus_punch * 2.4;
            l *= transient_boost;
            r *= transient_boost;

            // 2. Sub weight enhancer
            let sub_l = self.sub_lp_l.process(l, 92.0, 0.75, SvfMode::Lp12, sr);
            let sub_r = self.sub_lp_r.process(r, 92.0, 0.75, SvfMode::Lp12, sr);
            let sw = self.preset.bus_sub_weight.clamp(0.0, 0.6);
            l += sub_l * sw;
            r += sub_r * sw;

            // 3. ADAA1 analog tape glue + DC blocker + safety limiter (peak <= 1.0)
            let drv = self.preset.bus_drive.clamp(0.6, 4.0);
            let norm = 1.0 / drv.sqrt();
            l = self.dc_l.process(self.tape_l.process(l * drv) * norm);
            r = self.dc_r.process(self.tape_r.process(r * drv) * norm);

            let mg = self.master_gain * 1.11;
            out_l[i] = soft_limit(l * mg);
            out_r[i] = soft_limit(r * mg);
        }
    }
}

// ============================================================================
// Rich Factory Preset Banks & SympInstrument Control Surfaces
// ============================================================================

impl Fm6Preset {
    pub fn crystal_bells() -> Self {
        let mut p = Self::epiano_1();
        p.algorithm = Fm6Algorithm::Alg7;
        p.ops[1].coarse = 7.0; p.ops[1].output_level = 0.72;
        p.ops[3].coarse = 3.5; p.ops[3].output_level = 0.65;
        p.ops[5].coarse = 11.0; p.ops[5].output_level = 0.58;
        p.plate_mix = 0.42; p.plate_size = 0.82; p
    }
    pub fn drawbar_organ() -> Self {
        let mut p = Self::epiano_1();
        p.algorithm = Fm6Algorithm::Alg32;
        p.ops[0].coarse = 0.5; p.ops[0].output_level = 0.78;
        p.ops[1].coarse = 1.0; p.ops[1].output_level = 0.85;
        p.ops[2].coarse = 2.0; p.ops[2].output_level = 0.68;
        p.ops[3].coarse = 3.0; p.ops[3].output_level = 0.55;
        p.ops[4].coarse = 4.0; p.ops[4].output_level = 0.48;
        p.ops[5].coarse = 8.0; p.ops[5].output_level = 0.35;
        for op in &mut p.ops { op.rates = [0.98, 0.80, 0.80, 0.85]; op.levels = [1.0, 0.95, 0.95, 0.0]; }
        p.chorus_mix = 0.38; p.plate_mix = 0.24; p
    }
    pub fn marimba_mallet() -> Self {
        let mut p = Self::epiano_1();
        p.algorithm = Fm6Algorithm::Alg5;
        p.ops[1].coarse = 4.0; p.ops[1].output_level = 0.62;
        p.ops[1].rates = [0.99, 0.85, 0.85, 0.85]; p.ops[1].levels = [1.0, 0.0, 0.0, 0.0];
        p.ops[0].rates = [0.99, 0.55, 0.55, 0.70]; p.ops[0].levels = [1.0, 0.0, 0.0, 0.0];
        p.ops[5].output_level = 0.22; p.plate_mix = 0.26; p
    }
    pub fn metallic_clav() -> Self {
        let mut p = Self::lately_bass();
        p.algorithm = Fm6Algorithm::Alg1;
        p.feedback = 0.82; p.ops[1].coarse = 3.0; p.ops[1].output_level = 0.80;
        p.ops[0].rates = [0.99, 0.65, 0.60, 0.78]; p.ops[0].levels = [1.0, 0.10, 0.0, 0.0]; p
    }
    pub fn glass_pad() -> Self {
        let mut p = Self::epiano_1();
        p.algorithm = Fm6Algorithm::Alg7;
        for op in &mut p.ops { op.rates[0] = 0.28; op.rates[3] = 0.22; }
        p.chorus_mix = 0.46; p.plate_mix = 0.50; p.plate_size = 0.88; p
    }
    pub fn synth_harp() -> Self {
        let mut p = Self::epiano_1();
        p.algorithm = Fm6Algorithm::Alg5;
        p.ops[1].coarse = 2.0; p.ops[3].coarse = 6.0; p.ops[5].coarse = 9.0;
        p.ops[0].rates = [0.98, 0.42, 0.35, 0.45]; p.ops[0].levels = [1.0, 0.15, 0.0, 0.0];
        p.plate_mix = 0.38; p
    }
    pub fn sub_fm_bass() -> Self {
        let mut p = Self::lately_bass();
        p.ops[0].coarse = 0.5; p.ops[1].coarse = 1.0; p.ops[1].output_level = 0.45;
        p.feedback = 0.35; p.chorus_mix = 0.05; p.plate_mix = 0.06; p
    }
    pub fn digital_choir() -> Self {
        let mut p = Self::fm_brass();
        p.algorithm = Fm6Algorithm::Alg32;
        for op in &mut p.ops { op.rates[0] = 0.32; op.rates[3] = 0.28; }
        p.lfo_rate_hz = 4.6; p.lfo_pmd = 0.12; p.chorus_mix = 0.48; p.plate_mix = 0.48; p
    }
    pub fn tubular_chime() -> Self {
        let mut p = Self::crystal_bells();
        p.ops[1].coarse = 2.76; p.ops[3].coarse = 5.40; p.ops[5].coarse = 8.93;
        p.ops[0].rates = [0.99, 0.18, 0.14, 0.22]; p.ops[0].levels = [1.0, 0.10, 0.0, 0.0];
        p.plate_mix = 0.46; p
    }
}

const FM6_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Algorithm", "FM", 0.0, 3.0, 1.0, "", true),
    ParamSpec::new(1, "Feedback", "FM", 0.0, 1.0, 0.55, "", false),
    ParamSpec::new(2, "Mod Index", "FM", 0.0, 1.0, 0.58, "", false),
    ParamSpec::new(3, "Op2 Ratio", "FM", 0.5, 16.0, 1.0, "x", false),
    ParamSpec::new(4, "Brightness", "FM", 0.0, 1.0, 0.62, "", false),
    ParamSpec::new(5, "Vintage 12-bit DAC", "Tone", 0.0, 1.0, 1.0, "", true),
    ParamSpec::new(6, "LFO Speed", "Mod", 0.1, 15.0, 4.2, "Hz", false),
    ParamSpec::new(7, "LFO Amp Depth", "Mod", 0.0, 1.0, 0.18, "", false),
    ParamSpec::new(8, "LFO Pitch Depth", "Mod", 0.0, 2.0, 0.04, "st", false),
    ParamSpec::new(9, "Chorus", "FX", 0.0, 1.0, 0.30, "", false),
    ParamSpec::new(10, "Reverb", "FX", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(11, "Master", "Out", 0.0, 1.0, 0.85, "", false),
];

const FM6_PRESETS: &[(&str, &str)] = &[
    ("Electric Tine 1", "Keys"),
    ("FM Brass", "Brass"),
    ("Solid FM Bass", "Bass"),
    ("Crystal Bells", "Bell"),
    ("Drawbar Organ", "Organ"),
    ("Marimba Mallet", "Mallet"),
    ("Metallic Clav", "Keys"),
    ("Glass Pad", "Pad"),
    ("Synth Harp", "Pluck"),
    ("Sub FM Bass", "Bass"),
    ("Digital Choir", "Pad"),
    ("Tubular Chime", "Bell"),
];

impl SympInstrument for SympFm6Engine {
    fn instrument_id(&self) -> &'static str { "org.symp.fm6" }
    fn display_name(&self) -> &'static str { "SYMP FM-6" }
    fn category(&self) -> &'static str { "Synth" }
    fn param_specs(&self) -> &'static [ParamSpec] { FM6_PARAM_SPECS }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => match self.preset.algorithm {
                Fm6Algorithm::Alg1 => 0.0,
                Fm6Algorithm::Alg5 => 1.0,
                Fm6Algorithm::Alg7 => 2.0,
                Fm6Algorithm::Alg32 => 3.0,
            },
            1 => self.preset.feedback,
            2 => self.preset.ops[1].output_level,
            3 => self.preset.ops[1].coarse,
            4 => self.preset.ops[5].output_level,
            5 => if self.preset.dac_12bit { 1.0 } else { 0.0 },
            6 => self.preset.lfo_rate_hz,
            7 => self.preset.lfo_amd,
            8 => self.preset.lfo_pmd,
            9 => self.preset.chorus_mix,
            10 => self.preset.plate_mix,
            11 => self.preset.master_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = FM6_PARAM_SPECS.get(id as usize) else { return; };
        let v = spec.clamp(value);
        match id {
            0 => self.preset.algorithm = match v as u32 {
                0 => Fm6Algorithm::Alg1,
                1 => Fm6Algorithm::Alg5,
                2 => Fm6Algorithm::Alg7,
                _ => Fm6Algorithm::Alg32,
            },
            1 => self.preset.feedback = v,
            2 => self.preset.ops[1].output_level = v,
            3 => self.preset.ops[1].coarse = v,
            4 => self.preset.ops[5].output_level = v,
            5 => self.set_dac_12bit(v >= 0.5),
            6 => self.preset.lfo_rate_hz = v,
            7 => self.preset.lfo_amd = v,
            8 => self.preset.lfo_pmd = v,
            9 => self.preset.chorus_mix = v,
            10 => self.preset.plate_mix = v,
            11 => self.preset.master_gain = v,
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        FM6_PRESETS.len() + crate::presets_imported::IMPORTED_FM6_COUNT
    }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let total = self.preset_count();
        let idx = index.min(total - 1);
        if idx < FM6_PRESETS.len() {
            let (name, category) = FM6_PRESETS[idx];
            PresetMeta { index: idx, name, category, author: "SYMP Factory" }
        } else {
            let (name, category) = crate::presets_imported::imported_fm6_meta(idx - FM6_PRESETS.len());
            PresetMeta { index: idx, name, category, author: "SYMP Open Bank" }
        }
    }
    fn load_preset(&mut self, index: usize) {
        let total = self.preset_count();
        let idx = index.min(total - 1);
        let p = if idx < FM6_PRESETS.len() {
            match idx {
                0 => Fm6Preset::epiano_1(),
                1 => Fm6Preset::fm_brass(),
                2 => Fm6Preset::lately_bass(),
                3 => Fm6Preset::crystal_bells(),
                4 => Fm6Preset::drawbar_organ(),
                5 => Fm6Preset::marimba_mallet(),
                6 => Fm6Preset::metallic_clav(),
                7 => Fm6Preset::glass_pad(),
                8 => Fm6Preset::synth_harp(),
                9 => Fm6Preset::sub_fm_bass(),
                10 => Fm6Preset::digital_choir(),
                _ => Fm6Preset::tubular_chime(),
            }
        } else {
            crate::presets_imported::imported_fm6_preset(idx - FM6_PRESETS.len())
        };
        self.set_preset(p);
    }
    fn set_sample_rate(&mut self, sr: f32) { SympFm6Engine::set_sample_rate(self, sr); }
    fn reset(&mut self) { SympFm6Engine::reset(self); }
    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympFm6Engine::process(self, events, out_l, out_r);
    }
}

impl DrumKitPreset {
    pub fn arena_rock() -> Self {
        let mut p = Self::studio_maple();
        p.kick_f0_hz = 48.0; p.kick_decay_s = 0.32; p.kick_drive = 1.95;
        p.snare_f0_hz = 175.0; p.snare_body_decay_s = 0.22; p.snare_wire_amount = 0.92;
        p.room_mix = 0.45; p.bus_punch = 0.55; p.bus_drive = 1.85; p
    }
    pub fn jazz_brushes() -> Self {
        let mut p = Self::studio_maple();
        p.kick_f0_hz = 64.0; p.kick_decay_s = 0.28; p.kick_click = 0.25; p.kick_drive = 0.95;
        p.snare_f0_hz = 225.0; p.snare_wire_amount = 0.58; p.hat_tune = 1.15;
        p.room_mix = 0.30; p.bus_punch = 0.20; p.bus_drive = 1.05; p
    }
    pub fn vintage_70s_dry() -> Self {
        let mut p = Self::tight_funk();
        p.kick_f0_hz = 52.0; p.kick_decay_s = 0.14; p.snare_f0_hz = 165.0;
        p.snare_wire_decay_s = 0.11; p.room_mix = 0.08; p.bus_drive = 1.65; p
    }
    pub fn heavy_metal() -> Self {
        let mut p = Self::studio_maple();
        p.kick_f0_hz = 50.0; p.kick_click = 0.95; p.kick_pitch_sweep = 3.2; p.kick_drive = 2.4;
        p.snare_f0_hz = 215.0; p.snare_wire_amount = 0.96; p.bus_punch = 0.72; p.bus_drive = 2.2; p
    }
    pub fn lo_fi_boom_bap() -> Self {
        let mut p = Self::tight_funk();
        p.kick_f0_hz = 46.0; p.kick_click = 0.35; p.bus_sub_weight = 0.45;
        p.snare_f0_hz = 158.0; p.hat_tune = 0.85; p.bus_drive = 2.4; p.room_mix = 0.14; p
    }
    pub fn electro_punch() -> Self {
        let mut p = Self::tight_funk();
        p.kick_f0_hz = 44.0; p.kick_decay_s = 0.38; p.kick_pitch_sweep = 3.6;
        p.clap_tail_s = 0.18; p.open_hat_decay_s = 0.55; p.bus_punch = 0.65; p
    }
}

const DRUMS_PARAM_SPECS: &[ParamSpec] = &[
    ParamSpec::new(0, "Kick Tune", "Kick", 35.0, 95.0, 54.0, "Hz", false),
    ParamSpec::new(1, "Kick Punch", "Kick", 0.5, 4.5, 2.35, "x", false),
    ParamSpec::new(2, "Kick Click", "Kick", 0.0, 1.0, 0.62, "", false),
    ParamSpec::new(3, "Snare Tune", "Snare", 120.0, 320.0, 196.0, "Hz", false),
    ParamSpec::new(4, "Snare Snap", "Snare", 0.0, 1.0, 0.78, "", false),
    ParamSpec::new(5, "Hat Decay", "Hats", 0.08, 1.2, 0.38, "s", false),
    ParamSpec::new(6, "Tom Tune", "Toms", 65.0, 180.0, 98.0, "Hz", false),
    ParamSpec::new(7, "Crash Shimmer", "Cymbal", 0.0, 1.0, 0.55, "", false),
    ParamSpec::new(8, "Room Mix", "Room", 0.0, 1.0, 0.22, "", false),
    ParamSpec::new(9, "Bus Punch", "Bus", 0.0, 1.0, 0.38, "", false),
    ParamSpec::new(10, "Tape Drive", "Bus", 0.6, 4.0, 1.32, "x", false),
    ParamSpec::new(11, "Master", "Out", 0.0, 1.0, 0.90, "", false),
];

const DRUMS_PRESETS: &[(&str, &str)] = &[
    ("Studio Maple", "Acoustic Kit"),
    ("Tight Funk", "Funk Kit"),
    ("Arena Rock", "Rock Kit"),
    ("Jazz Brushes", "Jazz Kit"),
    ("Vintage 70s Dry", "Vintage Kit"),
    ("Heavy Metal", "Metal Kit"),
    ("Lo-Fi Boom Bap", "Hip-Hop Kit"),
    ("Electro Punch", "Hybrid Kit"),
];

impl SympInstrument for SympDrumsEngine {
    fn instrument_id(&self) -> &'static str { "org.symp.drums" }
    fn display_name(&self) -> &'static str { "SYMP Drums" }
    fn category(&self) -> &'static str { "Drums" }
    fn param_specs(&self) -> &'static [ParamSpec] { DRUMS_PARAM_SPECS }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.preset.kick_f0_hz,
            1 => self.preset.kick_pitch_sweep,
            2 => self.preset.kick_click,
            3 => self.preset.snare_f0_hz,
            4 => self.preset.snare_wire_amount,
            5 => self.preset.open_hat_decay_s,
            6 => self.preset.lo_tom_hz,
            7 => self.preset.crash_shimmer,
            8 => self.preset.room_mix,
            9 => self.preset.bus_punch,
            10 => self.preset.bus_drive,
            11 => self.master_gain,
            _ => 0.0,
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let Some(spec) = DRUMS_PARAM_SPECS.get(id as usize) else { return; };
        let v = spec.clamp(value);
        match id {
            0 => self.preset.kick_f0_hz = v,
            1 => self.preset.kick_pitch_sweep = v,
            2 => self.preset.kick_click = v,
            3 => self.preset.snare_f0_hz = v,
            4 => self.preset.snare_wire_amount = v,
            5 => self.preset.open_hat_decay_s = v,
            6 => self.preset.lo_tom_hz = v,
            7 => self.preset.crash_shimmer = v,
            8 => self.preset.room_mix = v,
            9 => self.preset.bus_punch = v,
            10 => self.preset.bus_drive = v,
            11 => self.master_gain = v,
            _ => {}
        }
    }

    fn preset_count(&self) -> usize { DRUMS_PRESETS.len() }
    fn preset_meta(&self, index: usize) -> PresetMeta {
        let idx = index.min(DRUMS_PRESETS.len() - 1);
        let (name, category) = DRUMS_PRESETS[idx];
        PresetMeta { index: idx, name, category, author: "SYMP Factory" }
    }
    fn load_preset(&mut self, index: usize) {
        let p = match index.min(DRUMS_PRESETS.len() - 1) {
            0 => DrumKitPreset::studio_maple(),
            1 => DrumKitPreset::tight_funk(),
            2 => DrumKitPreset::arena_rock(),
            3 => DrumKitPreset::jazz_brushes(),
            4 => DrumKitPreset::vintage_70s_dry(),
            5 => DrumKitPreset::heavy_metal(),
            6 => DrumKitPreset::lo_fi_boom_bap(),
            _ => DrumKitPreset::electro_punch(),
        };
        self.set_preset(p);
    }
    fn set_sample_rate(&mut self, sr: f32) { SympDrumsEngine::set_sample_rate(self, sr); }
    fn reset(&mut self) { SympDrumsEngine::reset(self); }
    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        SympDrumsEngine::process(self, events, out_l, out_r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fm6_presets_render_cleanly_and_deterministically() {
        let presets = [
            Fm6Preset::epiano_1(),
            Fm6Preset::fm_brass(),
            Fm6Preset::lately_bass(),
        ];
        for preset in presets {
            let mut a = SympFm6Engine::new(48_000.0, preset);
            let mut b = SympFm6Engine::new(48_000.0, preset);
            let chord = [
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 60, velocity: 0.9 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 64, velocity: 0.85 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 67, velocity: 0.8 } },
            ];
            let release = [
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteOff { note: 60 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteOff { note: 64 } },
                SympEvent { sample_offset: 0, kind: SympEventKind::NoteOff { note: 67 } },
            ];

            let mut al = [0.0_f32; 64];
            let mut ar = [0.0_f32; 64];
            let mut bl = [0.0_f32; 64];
            let mut br = [0.0_f32; 64];
            let mut peak = 0.0_f32;
            let mut energy = 0.0_f32;

            for blk in 0..400 {
                let evs: &[SympEvent] = if blk == 0 {
                    &chord
                } else if blk == 250 {
                    &release
                } else {
                    &[]
                };
                a.process(evs, &mut al, &mut ar);
                b.process(evs, &mut bl, &mut br);
                assert_eq!(al, bl);
                assert_eq!(ar, br);
                for (&l, &r) in al.iter().zip(ar.iter()) {
                    assert!(l.is_finite() && r.is_finite());
                    peak = peak.max(l.abs()).max(r.abs());
                    energy += l * l + r * r;
                }
            }
            let rms = (energy / (400.0 * 128.0)).sqrt();
            assert!(rms > 0.02, "Expected audible FM output, got RMS={rms}");
            assert!(peak <= 1.0, "Peak exceeded 1.0: {peak}");
        }
    }

    #[test]
    fn drums_all_8_channels_and_choke_render_cleanly() {
        let kits = [DrumKitPreset::studio_maple(), DrumKitPreset::tight_funk()];
        let gm_notes = [36u8, 38, 39, 42, 46, 45, 48, 49];

        for kit in kits {
            let mut a = SympDrumsEngine::new(48_000.0, kit);
            let mut b = SympDrumsEngine::new(48_000.0, kit);
            let mut al = [0.0_f32; 64];
            let mut ar = [0.0_f32; 64];
            let mut bl = [0.0_f32; 64];
            let mut br = [0.0_f32; 64];
            let mut peak = 0.0_f32;
            let mut energy = 0.0_f32;

            for (idx, &note) in gm_notes.iter().enumerate() {
                let ev = [SympEvent {
                    sample_offset: 0,
                    kind: SympEventKind::NoteOn { note, velocity: 0.92 },
                }];
                let mut hit_energy = 0.0_f32;
                for blk in 0..120 {
                    let evs: &[SympEvent] = if blk == 0 { &ev } else { &[] };
                    a.process(evs, &mut al, &mut ar);
                    b.process(evs, &mut bl, &mut br);
                    assert_eq!(al, bl);
                    assert_eq!(ar, br);
                    for (&l, &r) in al.iter().zip(ar.iter()) {
                        assert!(l.is_finite() && r.is_finite());
                        peak = peak.max(l.abs()).max(r.abs());
                        hit_energy += l * l + r * r;
                    }
                }
                assert!(
                    hit_energy > 0.1,
                    "GM drum note {note} (idx {idx}) produced near-zero energy"
                );
                energy += hit_energy;
            }
            assert!(energy > 1.0);
            assert!(peak <= 1.0, "Peak exceeded 1.0: {peak}");
        }
    }

    #[test]
    fn drums_block_size_invariance_and_96khz_clean() {
        let total = 4096usize;
        let evs = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 36, velocity: 0.95 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 42, velocity: 0.85 } },
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 49, velocity: 0.90 } },
        ];

        let render = |block: usize| -> (Vec<f32>, Vec<f32>) {
            let mut eng = SympDrumsEngine::new(48_000.0, DrumKitPreset::studio_maple());
            let mut ol = vec![0.0_f32; total];
            let mut or = vec![0.0_f32; total];
            let mut pos = 0;
            while pos < total {
                let end = (pos + block).min(total);
                let slice_evs: &[SympEvent] = if pos == 0 { &evs } else { &[] };
                eng.process(slice_evs, &mut ol[pos..end], &mut or[pos..end]);
                pos = end;
            }
            (ol, or)
        };

        let (l32, r32) = render(32);
        let (l4096, r4096) = render(4096);
        assert_eq!(l32, l4096, "SympDrumsEngine left channel diverged between 32 and 4096 blocks");
        assert_eq!(r32, r4096, "SympDrumsEngine right channel diverged between 32 and 4096 blocks");

        // Verify 96 kHz sample-rate switching and clean bounded output
        let mut eng96 = SympDrumsEngine::new(48_000.0, DrumKitPreset::tight_funk());
        eng96.set_sample_rate(96_000.0);
        let mut l96 = vec![0.0_f32; 4096];
        let mut r96 = vec![0.0_f32; 4096];
        eng96.process(&evs, &mut l96, &mut r96);
        let mut peak = 0.0_f32;
        let mut energy = 0.0_f32;
        for (&l, &r) in l96.iter().zip(r96.iter()) {
            assert!(l.is_finite() && r.is_finite());
            peak = peak.max(l.abs()).max(r.abs());
            energy += l * l + r * r;
        }
        assert!(peak <= 1.0, "96 kHz drums peak exceeded 1.0: {peak}");
        assert!(energy > 1.0, "96 kHz drums produced insufficient energy: {energy}");
    }
}
