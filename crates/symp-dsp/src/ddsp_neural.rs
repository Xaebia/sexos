// SPDX-License-Identifier: GPL-3.0-only
//! Project SYMP — Real-Time `#![no_std]` Neural-Physical DDSP Synthesizer (`SympDdspEngine`).
//!
//! Clean-room pure-Rust Differentiable Digital Signal Processing (DDSP) inference engine
//! combining a 64-harmonic anti-aliased additive oscillator bank, a 4-band filtered-noise
//! subtractive residual, and a compact fixed-size `4 -> 12 -> 16` control-rate MLP decoder
//! (`DdspMlpDecoder`) evaluated every 32 samples.
//!
//! Hard real-time & numerical invariants:
//! - `#![no_std]`-compatible, zero external crate dependencies, zero third-party trademarks.
//! - Strict zero heap allocations in `process()`, `set_param()`, `load_preset()`, and
//!   `parse_sympddsp_weights()`.
//! - Strict Nyquist clamping (`k * f0 < 0.45 * sr`) with smooth upper-band taper so high notes
//!   never alias.
//! - Sample-rate invariant across 44.1 / 48 / 96 kHz, bit-deterministic, finite output (`|y| <= 1.0`).

#[allow(unused_imports)]
use crate::no_std_math::{F64Ext, FloatExt};

use core::f32::consts::{PI, TAU};

use symp_model::{
    midi_note_to_hz, ParamSpec, PresetMeta, SympEvent, SympEventKind, SympInstrument,
};

use crate::body_ir::{
    ddsp_preset_profile, AcousticTargetProfile, BodyIrConvolver, PitchSyncResidualShaper,
    ResidualShaperParams, DDSP_ATTACK_KNOTS, DDSP_RESIDUAL_BANDS, DDSP_TILT_BANDS,
    MAX_IR_TAPS_48K,
};
use crate::primitives::{Adaa1Tanh, SrDcBlocker};
use crate::rng::DetRng;
use crate::smoother::Smoother;
use crate::space::{soft_limit, FdnSpace};

// ============================================================================
// Architecture Constants
// ============================================================================

/// Number of partials in the anti-aliased additive oscillator bank.
pub const DDSP_HARMONICS: usize = 64;
/// Maximum simultaneous voices (supports mono/legato soloists and 8-voice polyphony).
pub const DDSP_MAX_VOICES: usize = 8;
/// Number of parallel `CytomicSvf` bands in the filtered-noise residual bank.
pub const DDSP_NOISE_BANDS: usize = 4;
/// Control-rate evaluation stride (samples per MLP inference tick).
pub const DDSP_CONTROL_STRIDE: usize = 32;

/// MLP input dimension: `(pitch_norm, loudness, expression, brightness)`.
pub const DDSP_MLP_IN: usize = 4;
/// MLP hidden layer width (`tanh` activation).
pub const DDSP_MLP_HIDDEN: usize = 12;
/// MLP output dimension (`sigmoid` activation): 8 harmonic bands + 4 spectral controls + 4 noise bands.
pub const DDSP_MLP_OUT: usize = 16;

/// Number of automatable VST/CLAP parameters exposed by `SympDdspEngine`.
pub const DDSP_PARAM_COUNT: usize = 14;
/// Number of curated factory presets.
pub const DDSP_PRESET_COUNT: usize = 12;

/// Binary `.sympddsp` magic header bytes (v1).
pub const SYMPDDSP_MAGIC: [u8; 4] = *b"SDDS";
/// Binary `.sympddsp` format version (v1).
pub const SYMPDDSP_VERSION: u16 = 1;
/// Total number of `f32` parameters in `DdspMlpWeights` (`4*12 + 12 + 12*16 + 16 = 268`).
pub const SYMPDDSP_FLOAT_COUNT: usize =
    DDSP_MLP_HIDDEN * DDSP_MLP_IN + DDSP_MLP_HIDDEN + DDSP_MLP_OUT * DDSP_MLP_HIDDEN + DDSP_MLP_OUT;
/// Exact byte length of a serialized `.sympddsp` v1 weight blob (`12 + 268 * 4 = 1084` bytes).
pub const SYMPDDSP_BYTE_LEN: usize = 12 + SYMPDDSP_FLOAT_COUNT * 4;

/// Binary `.sympddsp` v2 bundle magic header bytes (`b"SDD2"`).
pub const SYMPDDSP_V2_MAGIC: [u8; 4] = *b"SDD2";
/// Binary `.sympddsp` v2 format version.
pub const SYMPDDSP_V2_VERSION: u16 = 2;
/// Fixed v2 header length in bytes.
pub const SYMPDDSP_V2_HEADER_LEN: usize = 16;
/// Minimum 48 kHz body IR length in a v2 `.sympddsp` bundle.
pub const SYMPDDSP_V2_MIN_IR_TAPS: usize = 256;
/// Maximum 48 kHz body IR length in a v2 `.sympddsp` bundle.
pub const SYMPDDSP_V2_MAX_IR_TAPS: usize = MAX_IR_TAPS_48K;
/// Number of 16-knot `[0, 80 ms]` attack transient knots in a v2 bundle.
pub const SYMPDDSP_V2_ATTACK_KNOTS: usize = DDSP_ATTACK_KNOTS;
/// Number of log-spaced *pp*-to-*ff* spectral tilt bands in a v2 bundle.
pub const SYMPDDSP_V2_TILT_BANDS: usize = DDSP_TILT_BANDS;
/// Number of residual spectral envelope bands in a v2 bundle.
pub const SYMPDDSP_V2_RESIDUAL_BANDS: usize = DDSP_RESIDUAL_BANDS;
/// Number of fixed payload `f32` scalars preceding `body_ir` in a v2 bundle (`268 + 16*4 + 1 + 8 = 341`).
pub const SYMPDDSP_V2_FIXED_FLOATS: usize =
    SYMPDDSP_FLOAT_COUNT + DDSP_ATTACK_KNOTS * 3 + DDSP_TILT_BANDS + 1 + DDSP_RESIDUAL_BANDS;

/// Strict Nyquist ceiling ratio for additive partials (`k * f0 < 0.45 * sr`).
const NYQUIST_CLAMP_RATIO: f32 = 0.45;
/// Smooth anti-aliasing taper band width below `NYQUIST_CLAMP_RATIO`.
const NYQUIST_TAPER_START: f32 = 0.40;

// ============================================================================
// Sample-Rate-Invariant Helpers
// ============================================================================

#[inline]
fn sr_decay(tau_s: f32, fs: f32) -> f32 {
    (-1.0 / (tau_s.max(1e-5) * fs.max(8000.0))).exp()
}

#[inline]
fn fast_sigmoid(x: f32) -> f32 {
    let z = x.clamp(-12.0, 12.0);
    1.0 / (1.0 + (-z).exp())
}

#[inline]
fn logit(p: f32) -> f32 {
    let c = p.clamp(0.015, 0.985);
    (c / (1.0 - c)).ln()
}

// ============================================================================
// Compact #![no_std] Control-Rate MLP Decoder & `.sympddsp` Binary Format
// ============================================================================

/// Error returned by [`parse_sympddsp_weights`] when validating external `.sympddsp` weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DdspWeightError {
    /// Slice length does not match [`SYMPDDSP_BYTE_LEN`].
    InvalidLength,
    /// Leading 4-byte magic does not equal `b"SDDS"`.
    InvalidMagic,
    /// Format version is unsupported.
    UnsupportedVersion(u16),
    /// Embedded `(in, hidden, out)` topology does not match `(4, 12, 16)`.
    DimensionMismatch,
    /// At least one weight is `NaN`, infinite, or outside `[-128.0, 128.0]`.
    NonFiniteWeight,
}

/// Fixed-size neural control weights for the `4 -> 12 -> 16` DDSP MLP decoder.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DdspMlpWeights {
    pub w1: [[f32; DDSP_MLP_IN]; DDSP_MLP_HIDDEN],
    pub b1: [f32; DDSP_MLP_HIDDEN],
    pub w2: [[f32; DDSP_MLP_HIDDEN]; DDSP_MLP_OUT],
    pub b2: [f32; DDSP_MLP_OUT],
}

impl DdspMlpWeights {
    /// All-zero weight table.
    pub const fn zeroed() -> Self {
        Self {
            w1: [[0.0; DDSP_MLP_IN]; DDSP_MLP_HIDDEN],
            b1: [0.0; DDSP_MLP_HIDDEN],
            w2: [[0.0; DDSP_MLP_HIDDEN]; DDSP_MLP_OUT],
            b2: [0.0; DDSP_MLP_OUT],
        }
    }

    /// Serialize weights into a compact `#![no_std]` `.sympddsp` binary payload.
    pub fn to_bytes(&self) -> [u8; SYMPDDSP_BYTE_LEN] {
        let mut out = [0u8; SYMPDDSP_BYTE_LEN];
        out[0..4].copy_from_slice(&SYMPDDSP_MAGIC);
        let ver = SYMPDDSP_VERSION.to_le_bytes();
        out[4] = ver[0];
        out[5] = ver[1];
        out[6] = DDSP_MLP_IN as u8;
        out[7] = DDSP_MLP_HIDDEN as u8;
        out[8] = DDSP_MLP_OUT as u8;
        out[9] = 0;
        out[10] = 0;
        out[11] = 0;

        let mut off = 12;
        let mut write_f32 = |v: f32| {
            let b = v.to_le_bytes();
            out[off] = b[0];
            out[off + 1] = b[1];
            out[off + 2] = b[2];
            out[off + 3] = b[3];
            off += 4;
        };

        for row in &self.w1 {
            for &v in row {
                write_f32(v);
            }
        }
        for &v in &self.b1 {
            write_f32(v);
        }
        for row in &self.w2 {
            for &v in row {
                write_f32(v);
            }
        }
        for &v in &self.b2 {
            write_f32(v);
        }
        out
    }
}

/// Parse and validate a compact binary `.sympddsp` weight buffer (`1084` bytes, zero allocations).
pub fn parse_sympddsp_weights(bytes: &[u8]) -> Result<DdspMlpWeights, DdspWeightError> {
    if bytes.len() != SYMPDDSP_BYTE_LEN {
        return Err(DdspWeightError::InvalidLength);
    }
    if bytes[0..4] != SYMPDDSP_MAGIC {
        return Err(DdspWeightError::InvalidMagic);
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != SYMPDDSP_VERSION {
        return Err(DdspWeightError::UnsupportedVersion(version));
    }
    if bytes[6] as usize != DDSP_MLP_IN
        || bytes[7] as usize != DDSP_MLP_HIDDEN
        || bytes[8] as usize != DDSP_MLP_OUT
    {
        return Err(DdspWeightError::DimensionMismatch);
    }

    let mut weights = DdspMlpWeights::zeroed();
    let mut off = 12;
    let read_f32 = |offset: &mut usize| -> Result<f32, DdspWeightError> {
        let i = *offset;
        *offset += 4;
        let v = f32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        if !v.is_finite() || v.abs() > 128.0 {
            return Err(DdspWeightError::NonFiniteWeight);
        }
        Ok(v)
    };

    for row in &mut weights.w1 {
        for cell in row.iter_mut() {
            *cell = read_f32(&mut off)?;
        }
    }
    for cell in &mut weights.b1 {
        *cell = read_f32(&mut off)?;
    }
    for row in &mut weights.w2 {
        for cell in row.iter_mut() {
            *cell = read_f32(&mut off)?;
        }
    }
    for cell in &mut weights.b2 {
        *cell = read_f32(&mut off)?;
    }

    Ok(weights)
}

/// Complete v2 `.sympddsp` (`b"SDD2"`) neural-physical profile:
/// MLP weights + 16-knot `[0, 80 ms]` attack curves + 16-band *pp*-to-*ff* tilt curve
/// + residual shaper ceiling/bands + 256..=1024-tap 48 kHz body IR.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DdspV2Profile {
    pub weights: DdspMlpWeights,
    pub attack_pitch_cents: [f32; DDSP_ATTACK_KNOTS],
    pub attack_noise_burst: [f32; DDSP_ATTACK_KNOTS],
    pub attack_subharmonic: [f32; DDSP_ATTACK_KNOTS],
    pub tilt_pp_to_ff: [f32; DDSP_TILT_BANDS],
    pub residual_lowpass_hz: f32,
    pub residual_bands: [f32; DDSP_RESIDUAL_BANDS],
    pub body_ir_len: usize,
    pub body_ir: [f32; MAX_IR_TAPS_48K],
}

impl DdspV2Profile {
    /// Zeroed v2 profile with neutral Dirac `[1.0]` body IR.
    pub const fn zeroed() -> Self {
        let mut body_ir = [0.0_f32; MAX_IR_TAPS_48K];
        body_ir[0] = 1.0;
        Self {
            weights: DdspMlpWeights::zeroed(),
            attack_pitch_cents: [0.0; DDSP_ATTACK_KNOTS],
            attack_noise_burst: [0.0; DDSP_ATTACK_KNOTS],
            attack_subharmonic: [0.0; DDSP_ATTACK_KNOTS],
            tilt_pp_to_ff: [0.0; DDSP_TILT_BANDS],
            residual_lowpass_hz: 3_200.0,
            residual_bands: [0.5; DDSP_RESIDUAL_BANDS],
            body_ir_len: SYMPDDSP_V2_MIN_IR_TAPS,
            body_ir,
        }
    }

    /// Construct a `DdspV2Profile` from a factory preset's MLP weights and calibrated acoustic profile.
    pub fn from_preset(preset: DdspPreset) -> Self {
        let weights = preset_mlp_weights(preset);
        let prof = ddsp_preset_profile(preset.index());
        Self::from_weights_and_profile(weights, prof)
    }

    /// Construct a `DdspV2Profile` from explicit MLP weights and a static [`AcousticTargetProfile`].
    pub fn from_weights_and_profile(
        weights: DdspMlpWeights,
        prof: &AcousticTargetProfile,
    ) -> Self {
        let mut out = Self::zeroed();
        out.weights = weights;
        out.attack_pitch_cents = prof.attack_pitch_cents;
        out.attack_noise_burst = prof.attack_noise_burst;
        out.attack_subharmonic = prof.attack_subharmonic;
        out.tilt_pp_to_ff = prof.tilt_pp_to_ff;
        out.residual_lowpass_hz = prof.residual_lowpass_hz.clamp(200.0, 12_000.0);
        out.residual_bands = prof.residual_bands;
        let ir_len = prof
            .body_ir_48k
            .len()
            .clamp(SYMPDDSP_V2_MIN_IR_TAPS, SYMPDDSP_V2_MAX_IR_TAPS);
        // Round down to multiple of 4 to match v2 header contract.
        let ir_len = (ir_len & !3).max(SYMPDDSP_V2_MIN_IR_TAPS);
        out.body_ir_len = ir_len;
        out.body_ir.fill(0.0);
        let copy_n = prof.body_ir_48k.len().min(ir_len);
        out.body_ir[..copy_n].copy_from_slice(&prof.body_ir_48k[..copy_n]);
        out
    }

    /// Active 48 kHz body IR slice (`body_ir_len` taps).
    #[inline]
    pub fn body_ir_slice(&self) -> &[f32] {
        let len = self.body_ir_len.clamp(1, MAX_IR_TAPS_48K);
        &self.body_ir[..len]
    }

    /// Exact serialized byte length for a given `ir_taps` count (`256..=1024`).
    #[inline]
    pub const fn byte_len_for_taps(ir_taps: usize) -> usize {
        SYMPDDSP_V2_HEADER_LEN + (SYMPDDSP_V2_FIXED_FLOATS + ir_taps) * 4
    }

    /// Serialize this v2 profile into `out` with zero heap allocations.
    pub fn write_bytes(&self, out: &mut [u8]) -> Result<usize, DdspWeightError> {
        let ir_taps = self.body_ir_len;
        if !(SYMPDDSP_V2_MIN_IR_TAPS..=SYMPDDSP_V2_MAX_IR_TAPS).contains(&ir_taps)
            || ir_taps % 4 != 0
        {
            return Err(DdspWeightError::DimensionMismatch);
        }
        let needed = Self::byte_len_for_taps(ir_taps);
        if out.len() < needed {
            return Err(DdspWeightError::InvalidLength);
        }

        out[0..4].copy_from_slice(&SYMPDDSP_V2_MAGIC);
        let ver = SYMPDDSP_V2_VERSION.to_le_bytes();
        out[4] = ver[0];
        out[5] = ver[1];
        let taps_b = (ir_taps as u16).to_le_bytes();
        out[6] = taps_b[0];
        out[7] = taps_b[1];
        out[8] = SYMPDDSP_V2_ATTACK_KNOTS as u8;
        out[9] = SYMPDDSP_V2_TILT_BANDS as u8;
        out[10] = SYMPDDSP_V2_RESIDUAL_BANDS as u8;
        out[11..16].fill(0);

        let mut off = SYMPDDSP_V2_HEADER_LEN;
        let mut write_f32 = |v: f32| {
            let b = v.to_le_bytes();
            out[off] = b[0];
            out[off + 1] = b[1];
            out[off + 2] = b[2];
            out[off + 3] = b[3];
            off += 4;
        };

        for row in &self.weights.w1 {
            for &v in row {
                write_f32(v);
            }
        }
        for &v in &self.weights.b1 {
            write_f32(v);
        }
        for row in &self.weights.w2 {
            for &v in row {
                write_f32(v);
            }
        }
        for &v in &self.weights.b2 {
            write_f32(v);
        }
        for &v in &self.attack_pitch_cents {
            write_f32(v);
        }
        for &v in &self.attack_noise_burst {
            write_f32(v);
        }
        for &v in &self.attack_subharmonic {
            write_f32(v);
        }
        for &v in &self.tilt_pp_to_ff {
            write_f32(v);
        }
        write_f32(self.residual_lowpass_hz);
        for &v in &self.residual_bands {
            write_f32(v);
        }
        for &v in &self.body_ir[..ir_taps] {
            write_f32(v);
        }

        Ok(needed)
    }
}

/// Zero-allocation parser and validator for v2 `.sympddsp` (`b"SDD2"`) bundles.
pub fn parse_sympddsp_v2_into(
    bytes: &[u8],
    out: &mut DdspV2Profile,
) -> Result<(), DdspWeightError> {
    if bytes.len() < SYMPDDSP_V2_HEADER_LEN {
        return Err(DdspWeightError::InvalidLength);
    }
    if bytes[0..4] != SYMPDDSP_V2_MAGIC {
        return Err(DdspWeightError::InvalidMagic);
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != SYMPDDSP_V2_VERSION {
        return Err(DdspWeightError::UnsupportedVersion(version));
    }
    let ir_taps = u16::from_le_bytes([bytes[6], bytes[7]]) as usize;
    if !(SYMPDDSP_V2_MIN_IR_TAPS..=SYMPDDSP_V2_MAX_IR_TAPS).contains(&ir_taps)
        || ir_taps % 4 != 0
    {
        return Err(DdspWeightError::DimensionMismatch);
    }
    if bytes[8] as usize != SYMPDDSP_V2_ATTACK_KNOTS
        || bytes[9] as usize != SYMPDDSP_V2_TILT_BANDS
        || bytes[10] as usize != SYMPDDSP_V2_RESIDUAL_BANDS
    {
        return Err(DdspWeightError::DimensionMismatch);
    }

    let expected_len = DdspV2Profile::byte_len_for_taps(ir_taps);
    if bytes.len() != expected_len {
        return Err(DdspWeightError::InvalidLength);
    }

    let mut off = SYMPDDSP_V2_HEADER_LEN;
    let read_bounded = |offset: &mut usize, lo: f32, hi: f32| -> Result<f32, DdspWeightError> {
        let i = *offset;
        *offset += 4;
        let v = f32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        if !v.is_finite() || v < lo || v > hi {
            return Err(DdspWeightError::NonFiniteWeight);
        }
        Ok(v)
    };

    let mut parsed = DdspV2Profile::zeroed();
    for row in &mut parsed.weights.w1 {
        for cell in row.iter_mut() {
            *cell = read_bounded(&mut off, -128.0, 128.0)?;
        }
    }
    for cell in &mut parsed.weights.b1 {
        *cell = read_bounded(&mut off, -128.0, 128.0)?;
    }
    for row in &mut parsed.weights.w2 {
        for cell in row.iter_mut() {
            *cell = read_bounded(&mut off, -128.0, 128.0)?;
        }
    }
    for cell in &mut parsed.weights.b2 {
        *cell = read_bounded(&mut off, -128.0, 128.0)?;
    }
    for cell in &mut parsed.attack_pitch_cents {
        *cell = read_bounded(&mut off, -100.0, 100.0)?;
    }
    for cell in &mut parsed.attack_noise_burst {
        *cell = read_bounded(&mut off, 0.0, 4.0)?;
    }
    for cell in &mut parsed.attack_subharmonic {
        *cell = read_bounded(&mut off, 0.0, 1.0)?;
    }
    for cell in &mut parsed.tilt_pp_to_ff {
        *cell = read_bounded(&mut off, -24.0, 24.0)?;
    }
    parsed.residual_lowpass_hz = read_bounded(&mut off, 200.0, 12_000.0)?;
    for cell in &mut parsed.residual_bands {
        *cell = read_bounded(&mut off, 0.0, 2.0)?;
    }
    parsed.body_ir_len = ir_taps;
    for cell in &mut parsed.body_ir[..ir_taps] {
        *cell = read_bounded(&mut off, -4.0, 4.0)?;
    }

    *out = parsed;
    Ok(())
}

/// Compact `#![no_std]` fixed-size `4 -> 12 -> 16` control-rate MLP decoder.
///
/// Maps `(pitch_norm, loudness, expression, brightness)` into 8 harmonic spectral-envelope
/// bands, 4 harmonic-shaping controls (rolloff, odd/even balance, formant shift, resonance),
/// and 4 filtered-noise residual band gains.
#[derive(Debug, Clone, Copy)]
pub struct DdspMlpDecoder {
    weights: DdspMlpWeights,
    last_out: [f32; DDSP_MLP_OUT],
}

impl DdspMlpDecoder {
    pub fn new(weights: DdspMlpWeights) -> Self {
        Self {
            weights,
            last_out: [0.5; DDSP_MLP_OUT],
        }
    }

    #[inline]
    pub fn set_weights(&mut self, weights: DdspMlpWeights) {
        self.weights = weights;
    }

    #[inline]
    pub fn weights(&self) -> &DdspMlpWeights {
        &self.weights
    }

    #[inline]
    pub fn last_output(&self) -> &[f32; DDSP_MLP_OUT] {
        &self.last_out
    }

    /// Evaluate the `4 -> 12 -> 16` `tanh -> sigmoid` network (zero allocations).
    #[inline]
    pub fn eval(&mut self, inputs: [f32; DDSP_MLP_IN]) -> [f32; DDSP_MLP_OUT] {
        // Center normalized [0, 1] control inputs into [-1, 1] for symmetric tanh response.
        let x = [
            inputs[0].clamp(0.0, 1.0) * 2.0 - 1.0,
            inputs[1].clamp(0.0, 1.0) * 2.0 - 1.0,
            inputs[2].clamp(0.0, 1.0) * 2.0 - 1.0,
            inputs[3].clamp(0.0, 1.0) * 2.0 - 1.0,
        ];

        let mut hidden = [0.0_f32; DDSP_MLP_HIDDEN];
        for j in 0..DDSP_MLP_HIDDEN {
            let row = &self.weights.w1[j];
            let acc = self.weights.b1[j]
                + row[0] * x[0]
                + row[1] * x[1]
                + row[2] * x[2]
                + row[3] * x[3];
            hidden[j] = acc.tanh();
        }

        let mut out = [0.0_f32; DDSP_MLP_OUT];
        for k in 0..DDSP_MLP_OUT {
            let row = &self.weights.w2[k];
            let mut acc = self.weights.b2[k];
            for j in 0..DDSP_MLP_HIDDEN {
                acc += row[j] * hidden[j];
            }
            out[k] = fast_sigmoid(acc);
        }

        self.last_out = out;
        out
    }
}

// ============================================================================
// Curated Presets & Analytically Calibrated Neural Weight Profiles
// ============================================================================

/// The 12 curated neural-physical DDSP presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DdspPreset {
    SoloViolinNeural = 0,
    SoloCelloNeural = 1,
    TenorSaxNeural = 2,
    JazzTrumpetNeural = 3,
    ConcertFluteNeural = 4,
    PolyphonicNylonGuitar = 5,
    PolyphonicSteelGuitar = 6,
    BassClarinetNeural = 7,
    UprightAcousticBass = 8,
    GlassHarmonicHarp = 9,
    EtherealVocalChoir = 10,
    HybridSynthAcoustic = 11,
}

impl DdspPreset {
    pub const ALL: [DdspPreset; DDSP_PRESET_COUNT] = [
        Self::SoloViolinNeural,
        Self::SoloCelloNeural,
        Self::TenorSaxNeural,
        Self::JazzTrumpetNeural,
        Self::ConcertFluteNeural,
        Self::PolyphonicNylonGuitar,
        Self::PolyphonicSteelGuitar,
        Self::BassClarinetNeural,
        Self::UprightAcousticBass,
        Self::GlassHarmonicHarp,
        Self::EtherealVocalChoir,
        Self::HybridSynthAcoustic,
    ];

    #[inline]
    pub fn from_index(index: usize) -> Self {
        Self::ALL[index.min(DDSP_PRESET_COUNT - 1)]
    }

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn meta(self) -> PresetMeta {
        match self {
            Self::SoloViolinNeural => PresetMeta {
                index: 0,
                name: "Solo Violin Neural",
                category: "Strings",
                author: "SYMP Neural Lab",
            },
            Self::SoloCelloNeural => PresetMeta {
                index: 1,
                name: "Solo Cello Neural",
                category: "Strings",
                author: "SYMP Neural Lab",
            },
            Self::TenorSaxNeural => PresetMeta {
                index: 2,
                name: "Tenor Sax Neural",
                category: "Winds",
                author: "SYMP Neural Lab",
            },
            Self::JazzTrumpetNeural => PresetMeta {
                index: 3,
                name: "Jazz Trumpet Neural",
                category: "Brass",
                author: "SYMP Neural Lab",
            },
            Self::ConcertFluteNeural => PresetMeta {
                index: 4,
                name: "Concert Flute Neural",
                category: "Winds",
                author: "SYMP Neural Lab",
            },
            Self::PolyphonicNylonGuitar => PresetMeta {
                index: 5,
                name: "Polyphonic Nylon Guitar",
                category: "Strings",
                author: "SYMP Neural Lab",
            },
            Self::PolyphonicSteelGuitar => PresetMeta {
                index: 6,
                name: "Polyphonic Steel Guitar",
                category: "Strings",
                author: "SYMP Neural Lab",
            },
            Self::BassClarinetNeural => PresetMeta {
                index: 7,
                name: "Bass Clarinet Neural",
                category: "Winds",
                author: "SYMP Neural Lab",
            },
            Self::UprightAcousticBass => PresetMeta {
                index: 8,
                name: "Upright Acoustic Bass",
                category: "Bass",
                author: "SYMP Neural Lab",
            },
            Self::GlassHarmonicHarp => PresetMeta {
                index: 9,
                name: "Glass Harmonic Harp",
                category: "World",
                author: "SYMP Neural Lab",
            },
            Self::EtherealVocalChoir => PresetMeta {
                index: 10,
                name: "Ethereal Vocal Choir",
                category: "Choir",
                author: "SYMP Neural Lab",
            },
            Self::HybridSynthAcoustic => PresetMeta {
                index: 11,
                name: "Hybrid Synth-Acoustic",
                category: "Hybrid",
                author: "SYMP Neural Lab",
            },
        }
    }
}

/// Complete acoustic & neural configuration for a single factory preset.
#[derive(Debug, Clone, Copy)]
struct PresetConfig {
    polyphonic: bool,
    plucked: bool,
    decay_ms: f32,
    sustain: f32,
    transient_ms: f32,
    transient_boost: f32,
    #[allow(dead_code)]
    body_hz: f32,
    #[allow(dead_code)]
    body_q: f32,
    body_mix: f32,
    /// Target 8-band harmonic spectral profile (`[0.05..0.95]`).
    band_targets: [f32; 8],
    /// How strongly dynamics/brightness open upper partials.
    dynamic_bloom: f32,
    /// Target 4-band noise residual profile (`Low, Mid, Presence, Air`).
    noise_targets: [f32; 4],
    /// Default parameter values matching `DDSP_PARAM_SPECS`.
    params: [f32; DDSP_PARAM_COUNT],
}

fn preset_config(preset: DdspPreset) -> PresetConfig {
    // Param order:
    // 0:Expression, 1:Brightness, 2:HarmonicRolloff, 3:OddEvenBalance, 4:FormantShift,
    // 5:NoiseAmount, 6:NoiseTone, 7:AttackMs, 8:ReleaseMs, 9:VibratoDepth,
    // 10:VibratoRate, 11:PortamentoMs, 12:ChamberMix, 13:MasterGain
    match preset {
        DdspPreset::SoloViolinNeural => PresetConfig {
            polyphonic: false,
            plucked: false,
            decay_ms: 180.0,
            sustain: 0.92,
            transient_ms: 32.0,
            transient_boost: 0.55,
            body_hz: 520.0,
            body_q: 1.6,
            body_mix: 0.34,
            band_targets: [0.88, 0.84, 0.78, 0.72, 0.64, 0.50, 0.32, 0.16],
            dynamic_bloom: 0.72,
            noise_targets: [0.18, 0.42, 0.72, 0.58],
            params: [0.80, 0.62, 0.36, 0.52, 0.05, 0.24, 0.68, 38.0, 210.0, 0.32, 5.8, 36.0, 0.28, 0.82],
        },
        DdspPreset::SoloCelloNeural => PresetConfig {
            polyphonic: true,
            plucked: false,
            decay_ms: 240.0,
            sustain: 0.90,
            transient_ms: 42.0,
            transient_boost: 0.48,
            body_hz: 240.0,
            body_q: 1.8,
            body_mix: 0.42,
            band_targets: [0.94, 0.88, 0.76, 0.60, 0.44, 0.28, 0.15, 0.08],
            dynamic_bloom: 0.68,
            noise_targets: [0.36, 0.55, 0.48, 0.26],
            params: [0.82, 0.46, 0.48, 0.48, -0.18, 0.22, 0.44, 52.0, 280.0, 0.28, 4.9, 44.0, 0.32, 0.84],
        },
        DdspPreset::TenorSaxNeural => PresetConfig {
            polyphonic: false,
            plucked: false,
            decay_ms: 160.0,
            sustain: 0.94,
            transient_ms: 26.0,
            transient_boost: 0.62,
            body_hz: 440.0,
            body_q: 1.5,
            body_mix: 0.30,
            band_targets: [0.86, 0.90, 0.74, 0.68, 0.52, 0.36, 0.20, 0.10],
            dynamic_bloom: 0.85,
            noise_targets: [0.24, 0.62, 0.54, 0.44],
            params: [0.82, 0.58, 0.42, 0.56, -0.06, 0.28, 0.52, 24.0, 170.0, 0.26, 5.2, 42.0, 0.24, 0.82],
        },
        DdspPreset::JazzTrumpetNeural => PresetConfig {
            polyphonic: false,
            plucked: false,
            decay_ms: 140.0,
            sustain: 0.95,
            transient_ms: 20.0,
            transient_boost: 0.65,
            body_hz: 820.0,
            body_q: 1.4,
            body_mix: 0.26,
            band_targets: [0.78, 0.92, 0.88, 0.82, 0.74, 0.58, 0.38, 0.20],
            dynamic_bloom: 0.95,
            noise_targets: [0.14, 0.36, 0.64, 0.52],
            params: [0.84, 0.68, 0.30, 0.48, 0.14, 0.18, 0.66, 18.0, 150.0, 0.24, 5.6, 28.0, 0.25, 0.80],
        },
        DdspPreset::ConcertFluteNeural => PresetConfig {
            polyphonic: false,
            plucked: false,
            decay_ms: 200.0,
            sustain: 0.92,
            transient_ms: 48.0,
            transient_boost: 0.82,
            body_hz: 960.0,
            body_q: 1.2,
            body_mix: 0.20,
            band_targets: [0.96, 0.62, 0.34, 0.18, 0.10, 0.06, 0.04, 0.02],
            dynamic_bloom: 0.48,
            noise_targets: [0.10, 0.28, 0.62, 0.86],
            params: [0.78, 0.52, 0.64, 0.46, 0.12, 0.34, 0.78, 34.0, 200.0, 0.30, 5.4, 24.0, 0.30, 0.82],
        },
        DdspPreset::PolyphonicNylonGuitar => PresetConfig {
            polyphonic: true,
            plucked: true,
            decay_ms: 520.0,
            sustain: 0.10,
            transient_ms: 18.0,
            transient_boost: 0.74,
            body_hz: 195.0,
            body_q: 2.0,
            body_mix: 0.44,
            band_targets: [0.95, 0.76, 0.56, 0.38, 0.24, 0.14, 0.08, 0.04],
            dynamic_bloom: 0.62,
            noise_targets: [0.38, 0.48, 0.56, 0.36],
            params: [0.80, 0.48, 0.54, 0.46, -0.10, 0.26, 0.50, 3.0, 380.0, 0.06, 4.8, 0.0, 0.26, 0.84],
        },
        DdspPreset::PolyphonicSteelGuitar => PresetConfig {
            polyphonic: true,
            plucked: true,
            decay_ms: 680.0,
            sustain: 0.12,
            transient_ms: 16.0,
            transient_boost: 0.86,
            body_hz: 230.0,
            body_q: 1.9,
            body_mix: 0.38,
            band_targets: [0.90, 0.84, 0.76, 0.64, 0.52, 0.38, 0.24, 0.14],
            dynamic_bloom: 0.78,
            noise_targets: [0.22, 0.42, 0.74, 0.76],
            params: [0.82, 0.70, 0.34, 0.52, 0.08, 0.30, 0.74, 2.0, 460.0, 0.05, 5.0, 0.0, 0.28, 0.82],
        },
        DdspPreset::BassClarinetNeural => PresetConfig {
            polyphonic: false,
            plucked: false,
            decay_ms: 190.0,
            sustain: 0.94,
            transient_ms: 30.0,
            transient_boost: 0.52,
            body_hz: 310.0,
            body_q: 1.5,
            body_mix: 0.32,
            band_targets: [0.94, 0.58, 0.72, 0.46, 0.38, 0.22, 0.12, 0.06],
            dynamic_bloom: 0.60,
            noise_targets: [0.34, 0.58, 0.44, 0.30],
            params: [0.82, 0.44, 0.50, 0.82, -0.22, 0.24, 0.42, 28.0, 190.0, 0.18, 4.6, 32.0, 0.26, 0.84],
        },
        DdspPreset::UprightAcousticBass => PresetConfig {
            polyphonic: false,
            plucked: true,
            decay_ms: 460.0,
            sustain: 0.08,
            transient_ms: 24.0,
            transient_boost: 0.78,
            body_hz: 118.0,
            body_q: 2.1,
            body_mix: 0.48,
            band_targets: [0.96, 0.72, 0.44, 0.26, 0.14, 0.08, 0.04, 0.02],
            dynamic_bloom: 0.54,
            noise_targets: [0.64, 0.52, 0.34, 0.18],
            params: [0.86, 0.38, 0.62, 0.44, -0.35, 0.28, 0.32, 4.0, 260.0, 0.04, 4.2, 18.0, 0.20, 0.88],
        },
        DdspPreset::GlassHarmonicHarp => PresetConfig {
            polyphonic: true,
            plucked: true,
            decay_ms: 920.0,
            sustain: 0.18,
            transient_ms: 22.0,
            transient_boost: 0.54,
            body_hz: 1480.0,
            body_q: 2.2,
            body_mix: 0.26,
            band_targets: [0.92, 0.68, 0.60, 0.52, 0.46, 0.36, 0.26, 0.18],
            dynamic_bloom: 0.66,
            noise_targets: [0.08, 0.20, 0.58, 0.82],
            params: [0.78, 0.74, 0.38, 0.66, 0.28, 0.22, 0.84, 6.0, 720.0, 0.10, 5.2, 0.0, 0.44, 0.80],
        },
        DdspPreset::EtherealVocalChoir => PresetConfig {
            polyphonic: true,
            plucked: false,
            decay_ms: 360.0,
            sustain: 0.92,
            transient_ms: 65.0,
            transient_boost: 0.38,
            body_hz: 680.0,
            body_q: 2.4,
            body_mix: 0.46,
            band_targets: [0.92, 0.82, 0.68, 0.48, 0.38, 0.26, 0.14, 0.08],
            dynamic_bloom: 0.52,
            noise_targets: [0.14, 0.34, 0.54, 0.74],
            params: [0.78, 0.50, 0.52, 0.50, 0.04, 0.28, 0.66, 130.0, 620.0, 0.26, 5.0, 12.0, 0.48, 0.80],
        },
        DdspPreset::HybridSynthAcoustic => PresetConfig {
            polyphonic: true,
            plucked: false,
            decay_ms: 280.0,
            sustain: 0.84,
            transient_ms: 28.0,
            transient_boost: 0.60,
            body_hz: 560.0,
            body_q: 1.7,
            body_mix: 0.30,
            band_targets: [0.88, 0.86, 0.82, 0.76, 0.68, 0.58, 0.44, 0.30],
            dynamic_bloom: 0.88,
            noise_targets: [0.20, 0.38, 0.64, 0.72],
            params: [0.82, 0.72, 0.28, 0.56, 0.16, 0.24, 0.72, 16.0, 360.0, 0.20, 5.5, 22.0, 0.36, 0.80],
        },
    }
}

pub const VIOLIN_TRAINED_MLP: DdspMlpWeights = DdspMlpWeights {
    w1: [
    [1.431640, 0.775880, 1.457633, 0.510617],
    [0.057223, -0.076960, 0.025595, 0.039394],
    [-0.847118, -0.370404, -0.250574, -0.301005],
    [0.882525, -0.132912, 0.144410, -0.822676],
    [0.646642, 0.013026, -0.338351, 0.082462],
    [4.330081, 0.982164, 1.001538, 0.488176],
    [-3.300075, -0.362675, 0.387402, -0.680082],
    [-3.184096, 0.246876, 0.101367, -0.407525],
    [-0.289022, 0.170064, 0.098255, -0.638538],
    [-0.128420, 1.140318, 0.513603, 0.211861],
    [0.817598, -0.925487, -0.497712, -0.554044],
    [-3.821509, 0.106101, 0.413848, 0.388553],
],
    b1: [0.219831, 0.862665, 0.589514, -0.803930, -0.799565, -0.239725, -0.823133, -0.741281, -0.886252, -0.758989, -0.376048, 0.558962],
    w2: [
    [-0.236739, 0.367986, -0.796299, -0.317348, 0.050626, -0.375239, -0.235660, -0.415763, -0.538097, -0.107525, -0.008333, -0.131166],
    [-0.301117, 0.102406, -0.100995, -0.599439, -0.276671, -1.089979, -0.152271, -0.441354, -0.608555, 0.243053, -0.471455, 0.258196],
    [0.096214, -0.248405, -0.228386, 0.174119, 0.040840, 1.012377, 0.657554, 0.131887, -0.000806, -0.447884, 0.167913, -0.177386],
    [0.347218, 0.175240, 0.325835, 0.438400, 0.189386, 1.604599, 0.268313, 0.810058, 0.040311, -0.368773, 0.366162, -0.033193],
    [0.294158, -0.070341, 0.575674, 0.149293, -0.450522, 1.174604, 1.030632, 1.070628, 0.034996, -0.056217, -0.147783, -0.600846],
    [1.069230, 0.170511, 0.651002, 0.281110, 0.272614, 1.457946, 0.743862, 0.996183, 0.291462, -1.285755, -0.669618, -0.974219],
    [0.742589, -0.017637, 0.394867, 0.336584, 0.031955, 1.373553, 0.618704, 0.702955, -0.098656, -0.842899, 0.060720, -0.956203],
    [0.287620, 0.414001, -0.143525, 0.552961, 0.018029, 0.668186, -0.559707, -0.577679, 0.019919, -0.742556, 0.041471, -0.917369],
    [0.180437, 0.072251, -0.415988, -0.865903, 0.181915, -0.470660, -0.723370, -0.762435, -0.505562, -0.184103, -0.371829, 0.569124],
    [-0.299470, 0.307718, -0.149131, 0.053110, -0.186672, 0.558690, -0.345191, -0.449310, -0.026508, 0.435689, 0.393462, 0.326605],
    [-0.864199, 0.173600, 0.308962, -0.148172, -0.675753, -0.156644, 1.278600, 1.438829, 0.042030, 0.991519, -0.000316, 1.198451],
    [-0.000070, 0.000074, 0.000001, 0.000072, 0.000010, -0.000005, -0.000019, -0.000004, 0.000002, 0.000054, -0.000001, 0.000055],
    [0.169115, 0.135825, 0.131956, 0.011011, 0.019904, 0.101089, -0.546070, -0.138198, 0.198760, 0.453173, 0.541025, -0.218465],
    [-0.213297, -0.367106, 0.036825, 0.211261, 0.130336, 0.299353, 0.163539, -0.222088, 0.496087, -0.348164, 0.077934, 1.376053],
    [-0.071284, -0.424893, 0.622939, 0.043872, 0.155074, -0.115056, -0.823934, 0.029712, 0.535154, 0.607357, 0.819177, 1.445698],
    [0.234048, -0.128089, 0.157904, 0.377037, 0.329374, 0.033295, 0.034190, 0.144988, 0.744450, 0.128524, 0.117487, 0.407000],
],
    b2: [0.644569, 0.718548, 0.379366, 0.031353, -0.651658, -0.645135, -0.603669, -0.526359, 0.695947, -0.413183, -0.306888, 0.000000, 0.148704, -0.516066, -0.451435, -0.679339],
};

pub const CELLO_TRAINED_MLP: DdspMlpWeights = DdspMlpWeights {
    w1: [
    [-0.428650, -1.070418, -0.419566, -0.494706],
    [1.326683, 0.052058, 0.146441, -0.109931],
    [-1.672074, 0.159771, 0.328866, -0.175146],
    [0.893095, -0.214689, 0.008692, -0.369497],
    [0.013462, -0.135611, -0.482566, 0.280336],
    [-1.900617, 1.575344, 1.595379, 1.091625],
    [-1.555143, -0.289712, 0.390810, -0.478727],
    [0.605266, 0.006475, -0.130187, -0.453058],
    [0.066852, 0.122356, 0.056981, -0.431135],
    [-0.822685, 0.186683, -0.408277, -0.258146],
    [0.518974, -0.320747, 0.085995, -0.126470],
    [-1.813890, -0.300399, -0.039507, -0.009912],
],
    b1: [0.856698, 0.624095, 0.704276, -0.568441, -0.457932, 0.536880, -0.824315, -0.602821, -0.752234, -0.591350, -0.357271, 0.449480],
    w2: [
    [-0.893715, 0.449812, -0.928117, 0.322500, 0.005138, -2.096534, -0.411792, 0.011319, -0.104463, -0.769836, 0.033420, -0.722523],
    [-0.586956, -0.105971, 0.975510, -0.050977, 0.139276, -1.364561, 0.306388, 0.387569, 0.144896, 0.558214, 0.159679, 0.596410],
    [-0.310361, -0.077677, -0.112338, 0.391028, 0.150429, 0.087595, 0.669836, 0.574786, -0.177769, 0.379388, 0.622760, 0.092210],
    [0.439317, -0.778700, -1.005856, 0.506230, -0.004498, 1.248831, 1.306552, 0.340627, -0.501936, 0.572087, 0.265350, -0.880342],
    [0.795168, 0.168440, -0.905489, 0.221245, 0.131885, 1.370137, 0.436318, 0.544739, -0.061502, 0.007451, 0.389831, -0.896184],
    [0.903922, 0.247903, -0.031262, 0.034643, 0.546689, 0.868285, 0.276850, 0.719281, 0.322342, 0.438817, 0.025129, -0.506133],
    [0.043495, -0.255035, -0.738799, 0.209819, 0.174506, 0.613268, 0.545678, 0.063123, 0.001481, 0.030815, 0.086162, -0.679345],
    [0.193495, -0.143576, -0.484145, 0.345725, 0.181511, -0.619267, 0.347555, 0.140168, 0.113736, 0.011081, -0.409311, -0.687621],
    [-0.026560, 0.018124, 1.174300, -0.579962, -0.144643, -0.030538, -0.199442, -0.517792, -0.242759, 0.238987, -0.249572, 0.789150],
    [0.189314, -0.375104, 0.054532, -0.131923, 0.228969, -0.334136, 0.443582, 0.026903, -0.034623, 0.360168, -0.176749, 0.118149],
    [0.703275, -1.244511, 0.252230, -0.291602, -0.028485, 0.465400, 1.436488, -0.167449, -0.008131, 0.890981, -0.385271, 0.360488],
    [-0.000070, 0.000074, 0.000001, 0.000072, 0.000010, -0.000005, -0.000019, -0.000004, 0.000002, 0.000054, -0.000001, 0.000055],
    [-0.570350, 0.059854, 0.177439, 0.044537, -0.149085, -0.447251, -0.328607, -0.226519, 0.230587, -0.127173, 0.144330, 0.178678],
    [0.786322, -0.278858, -0.261609, 0.147064, -0.134993, 0.771441, 0.323974, 0.338687, -0.005104, 0.117381, 0.000551, 0.148814],
    [0.423421, 0.584632, 0.726741, 0.395016, 0.406886, 0.986064, 0.090326, 0.799193, 0.716244, 0.335448, 0.626329, 0.736038],
    [0.098068, -0.087354, 0.159754, 0.351163, -0.172408, 0.416946, 0.629424, 0.733433, 0.829721, 0.621086, 0.167059, -0.052192],
],
    b2: [0.467517, 0.203854, 0.199075, 0.259552, -0.238644, -0.542287, -0.515624, -0.491471, 0.516734, -0.106612, 0.110133, 0.000000, 0.179852, -0.279344, -0.734252, -0.691321],
};

pub const TENOR_SAX_TRAINED_MLP: DdspMlpWeights = DdspMlpWeights {
    w1: [
    [-0.582236, -0.857096, -0.234268, -0.444364],
    [-0.310350, -0.504288, -0.415005, -0.440481],
    [-0.384138, -0.214706, -0.035456, -0.072156],
    [0.756373, 0.546058, 0.801327, -0.211468],
    [1.208870, -0.851250, -1.185470, -0.121881],
    [-0.749421, 1.749003, 1.770614, 1.599099],
    [0.161048, 1.066453, 1.776265, -0.217159],
    [0.165384, 0.489525, 0.346890, -0.664439],
    [0.105714, 0.055677, -0.013568, -0.816801],
    [-3.014065, 0.405812, -0.226993, -0.507615],
    [-1.082932, 0.796790, 1.201475, 0.398302],
    [-0.748209, 0.198188, 0.497936, 1.276359],
],
    b1: [0.422805, 0.304906, 0.774014, -0.959882, -0.405196, 0.556872, -1.454467, -0.989495, -0.794238, -1.088138, -0.275241, 0.807842],
    w2: [
    [0.280071, -0.311475, -0.792357, 0.778822, 1.362351, -2.658881, 2.345078, 0.727101, 0.152763, -1.564827, -0.569225, -1.078223],
    [0.711137, 0.725067, 0.761122, -1.311647, 0.769566, -1.124312, -1.610741, -1.130149, -0.435878, 1.024331, -0.906422, 0.281699],
    [-0.041167, -0.461238, -0.104644, 0.265215, 1.165765, -2.379319, 1.506388, 0.588612, -0.086722, 0.647838, -0.124258, -0.377752],
    [0.915424, 0.417869, 0.010638, 0.014515, 0.482942, -1.375732, 0.029490, 0.356575, -0.317075, 1.425155, 1.238684, -0.036983],
    [0.174648, 0.243040, 0.400311, 0.049340, -0.392414, -1.241033, 0.231963, 0.440591, 0.153441, 1.103291, -0.010853, -0.110708],
    [0.027999, 0.321106, 0.401868, -0.115632, -0.184251, -0.556747, -0.023289, 0.544062, 0.419621, 1.331533, -0.195195, -0.340443],
    [0.642846, 0.105300, -0.281338, -0.330021, -0.229559, 0.236685, -0.457932, 0.612943, 0.662736, 1.019574, 0.018863, -0.732373],
    [0.213410, 0.126706, -0.415240, -0.140174, -0.189532, 0.419872, -1.045844, 0.386313, 0.683211, 0.483648, -0.311252, -0.797525],
    [0.311702, -0.098206, 0.937955, -0.542700, 0.095750, 0.206937, -0.383792, -1.273860, -0.928162, -0.338609, -0.291889, 0.934035],
    [0.339080, -0.378930, -0.468620, 0.058067, 0.947478, -1.316939, 0.468877, 0.292837, 0.424991, -0.056417, -0.634061, -0.588289],
    [-0.300339, -0.590501, 0.798138, -0.970254, 0.316419, -0.821583, -0.220039, -0.417625, -0.134277, 0.367353, -0.575742, 0.651510],
    [-0.000070, 0.000074, 0.000001, 0.000072, 0.000010, -0.000005, -0.000019, -0.000004, 0.000002, 0.000054, -0.000001, 0.000055],
    [0.481592, 0.032951, 0.192001, 0.198050, -0.077218, -0.432478, 0.079806, 0.065329, 0.509003, 0.423753, 0.650043, 0.110240],
    [-0.220306, 0.116600, 0.348276, 0.176191, -0.314241, -0.740950, 0.283661, 0.211215, 0.182456, -0.268996, -0.074703, 0.385551],
    [-0.372907, -0.068844, 0.075130, -0.042060, 0.125869, -0.042425, 0.079893, 0.260764, 0.277376, -0.710220, -0.425383, 0.149237],
    [0.048808, 0.199723, -0.345799, 0.162387, -0.381349, 0.221207, 0.120343, 0.410832, 0.599696, -0.166406, -0.183773, -0.505588],
],
    b2: [0.460518, 0.608315, 0.333960, -0.645901, -0.766978, -0.703915, -0.814570, -0.745058, 0.713813, -0.639775, -0.120124, 0.000000, -0.461226, -0.001869, -0.045749, -0.586860],
};

pub const TRUMPET_TRAINED_MLP: DdspMlpWeights = DdspMlpWeights {
    w1: [
    [-0.588378, -0.049802, 0.672029, -0.440409],
    [2.032359, -0.392947, -0.293207, -0.386660],
    [-2.349766, 0.049052, 0.202050, -0.179385],
    [-0.190368, 1.435038, 1.699978, 1.514604],
    [2.032449, 0.146636, -0.210001, 0.216558],
    [1.824270, 0.283748, 0.307125, -0.185239],
    [2.295088, -0.081095, 0.664048, -0.445533],
    [-0.691652, 0.226231, 0.079721, -0.621624],
    [0.027008, 0.297623, 0.225533, -0.495880],
    [-3.392921, 0.208711, -0.472672, -0.181220],
    [-0.204588, -0.721609, -0.254942, -0.333181],
    [-3.182622, 0.017845, 0.321537, 0.451329],
],
    b1: [-0.611847, 0.589283, 0.405263, 0.363018, -0.796914, -0.501856, -1.007409, -1.041204, -0.932705, -0.388995, 0.158476, 0.702529],
    w2: [
    [-0.514771, 0.863049, -1.225832, 0.133815, 0.599556, 0.916728, 0.591975, -0.026528, 0.163739, -0.388406, -0.407948, -1.709010],
    [-0.025816, -0.477913, 1.028368, -0.017085, 0.126548, -0.885693, 0.024813, -0.279246, -0.169698, 0.841201, 0.081250, 0.385965],
    [0.321988, 0.400977, -0.040754, 0.525031, 0.062878, 0.220711, 1.046514, 0.269346, -0.273753, 2.426108, -0.081327, 0.654133],
    [0.774152, 0.149146, -0.095034, 1.463645, 0.368332, -0.101955, 0.369372, 1.348296, 0.331807, 0.767934, 0.004297, 0.378763],
    [0.733020, -0.421042, 0.204844, 1.415774, -0.226999, 0.373979, 0.766033, 0.898269, 0.308986, 0.759281, -0.021995, -0.607737],
    [0.659064, -0.518157, -0.068018, 0.934099, 0.395293, 0.704791, 0.788117, 0.854537, 0.568650, 1.037942, -1.031469, -0.760792],
    [0.871058, -1.100910, -0.197026, -0.216301, 0.423134, 1.083119, 0.661970, 0.416958, 0.391146, 0.152158, -0.522003, -0.666606],
    [-0.075443, -0.191477, -0.471138, -0.501116, 0.351462, 0.664121, 0.379525, -0.018749, 0.304283, -1.117231, -0.495435, -0.616950],
    [0.233424, -0.090066, 1.487864, -0.983164, -0.631988, -0.767203, -0.910303, -0.764672, -0.580319, -0.011837, -0.192491, 1.030959],
    [-0.070862, 0.326944, 0.503106, 0.242985, -0.177138, 0.116977, 0.251568, 0.037633, 0.070170, 0.118940, 0.147673, 0.375469],
    [0.479780, -1.318250, 1.389017, 0.272273, -0.964001, -0.473971, -0.345872, 0.743449, 0.337417, 2.927577, 0.739228, 1.346642],
    [-0.000070, 0.000074, 0.000001, 0.000072, 0.000010, -0.000005, -0.000019, -0.000004, 0.000002, 0.000054, -0.000001, 0.000055],
    [0.380700, -0.294115, 0.130585, -0.259269, 0.419614, -0.034009, 0.120681, 0.317137, 0.838845, 0.681084, 0.240372, -0.116592],
    [0.038837, 0.144382, -0.502911, 0.202744, -0.049234, -0.528268, -0.226891, -0.113196, 0.156248, 0.050364, -0.178250, -0.159717],
    [-0.303375, -0.048109, -0.073755, 0.303557, -0.075201, 0.852901, -0.051137, -0.022205, -0.103083, 0.195421, -0.019085, 0.069078],
    [0.374254, 0.214502, 0.092147, 0.150497, -0.148420, 0.389921, 0.419625, 0.642777, 0.685488, 0.313836, -0.327787, -0.259745],
],
    b2: [0.553680, 0.578114, 0.515034, -0.500299, -0.933627, -0.838871, -0.807582, -0.621563, 0.756539, -0.466837, -0.379172, 0.000000, -0.635398, 0.295975, -0.600659, -0.728780],
};

pub const PIANO_TRAINED_MLP: DdspMlpWeights = DdspMlpWeights {
    w1: [
    [-2.222908, 0.247448, 0.806899, -0.305803],
    [1.989846, 0.473974, 0.564813, 0.595343],
    [-1.088333, 0.328607, 0.491895, 0.091521],
    [-0.689266, 0.494679, 0.757504, -0.835453],
    [0.595528, -0.371953, -0.685439, 0.106547],
    [0.409562, 1.101705, 1.120246, 0.002977],
    [-1.747829, 0.171014, 0.928225, -0.804150],
    [-1.639333, 0.622219, 0.476450, -0.479353],
    [0.150746, 0.214141, 0.144064, -0.851989],
    [-2.288388, 1.008887, 0.341376, -0.020244],
    [-1.389757, 0.325803, 0.663484, 0.275644],
    [-1.347707, 0.449725, 0.733784, 0.975475],
],
    b1: [0.000223, 0.623239, 0.537264, -0.955196, -0.392615, -0.571701, -1.414689, -1.119340, -0.840961, -0.982558, -0.131976, 0.463766],
    w2: [
    [-0.510795, 1.097055, -1.127701, -0.004620, 0.738057, 1.642636, -0.502976, -0.500617, -0.135379, -0.789199, -0.580112, -0.389709],
    [0.562315, -0.940076, 0.607899, -0.429427, 0.069497, -0.841304, 1.161381, 0.940210, -0.547682, 1.191681, 0.047186, 0.471366],
    [1.535599, -0.156525, 0.765640, 0.182941, -0.516766, -0.390938, 1.079275, 0.714100, -0.821857, 1.363730, 0.361920, 0.947523],
    [1.037410, 1.360178, -0.153590, 0.312625, 0.159262, -0.830266, 0.496239, 1.220090, -0.862173, 1.563880, -0.108039, -0.269846],
    [-0.059835, 0.694438, 0.363997, 0.417190, -1.023231, -0.984891, 1.901064, 1.838680, -0.237296, 1.854328, 0.802535, -0.345709],
    [-0.396234, 0.729041, -0.121741, 0.095788, -0.118485, -0.611121, 1.474931, 1.558129, -0.022981, 0.606316, -0.723217, -0.881675],
    [-0.230587, -0.377214, -0.512323, 0.829831, 0.274000, 0.711644, 1.558693, 0.756925, -0.479134, -1.380954, -0.737205, -0.775011],
    [-0.587386, 0.125319, -0.601943, 0.524222, 0.284713, -0.027890, -0.432542, -0.295417, 0.613023, -0.336754, -0.354436, -0.711269],
    [0.540040, 0.271297, 0.999605, -1.109200, 0.535400, -0.322363, -2.242535, -1.773239, -0.740799, -0.494611, -0.388711, 0.985234],
    [-0.253826, -0.288799, 0.194694, 0.139565, -0.472543, 0.037188, 0.930544, 0.462651, -0.303093, -1.231539, -0.146311, 0.345132],
    [-0.879398, 0.346503, -0.732006, -0.536833, -0.538618, -0.297127, 0.647795, 0.868664, -0.817748, 1.138729, 0.063152, -0.453600],
    [-0.000070, 0.000074, 0.000001, 0.000072, 0.000010, -0.000005, -0.000019, -0.000004, 0.000002, 0.000054, -0.000001, 0.000055],
    [0.891788, 0.377790, -0.076125, 0.528156, 0.041132, 0.111051, -1.017555, -0.501286, 0.421082, -0.123412, -0.220218, -0.288949],
    [-0.598538, -0.175373, 0.062309, 0.056298, -0.466339, -0.569350, 0.779865, 0.560801, 0.413504, 0.430477, 0.332723, 0.029579],
    [-0.075263, -0.015088, -0.001328, 0.569266, 0.240230, 0.496006, 0.500921, 0.546991, 0.589369, 0.223101, -0.138802, -0.484547],
    [0.042421, -0.337766, -0.352324, 0.359101, 0.283305, 0.047416, 0.441692, 0.574749, 1.036622, 0.086975, -0.216805, -0.648100],
],
    b2: [0.571435, 0.622048, 0.185490, -0.537512, -0.813558, -0.468429, -0.331099, -0.784061, 0.711904, -0.163532, 1.529251, 0.000000, 0.046421, -0.562714, -0.669448, -0.726796],
};

/// Return the trained (`0..=3`) or analytically calibrated (`4..=11`) `4 -> 12 -> 16` neural
/// decoder weights for a factory preset.
///
/// The resulting weight matrix can be exported via [`DdspMlpWeights::to_bytes`] and reloaded via
/// [`parse_sympddsp_weights`], or replaced wholesale with externally trained `.sympddsp` weights.
pub fn preset_mlp_weights(preset: DdspPreset) -> DdspMlpWeights {
    match preset {
        DdspPreset::SoloViolinNeural => return VIOLIN_TRAINED_MLP,
        DdspPreset::SoloCelloNeural => return CELLO_TRAINED_MLP,
        DdspPreset::TenorSaxNeural => return TENOR_SAX_TRAINED_MLP,
        DdspPreset::JazzTrumpetNeural => return TRUMPET_TRAINED_MLP,
        _ => {}
    }
    let cfg = preset_config(preset);
    let mut w = DdspMlpWeights::zeroed();

    // Hidden layer (12 acoustic basis units driven by centered [pitch, loudness, expr, bright]):
    // 0: low-register warmth       6: brightness tilt
    // 1: high-register presence    7: pitch * loudness coupling
    // 2: mid-register body         8: expression swell
    // 3: dynamic bloom             9: bow/reed friction coupling
    // 4: forte saturation         10: upper-register air/chiff
    // 5: piano softness           11: dark damping
    w.w1 = [
        [-1.15,  0.15,  0.10, -0.25],
        [ 1.15,  0.20,  0.10,  0.30],
        [-0.35,  0.55,  0.45, -0.15],
        [ 0.10,  0.95,  0.85,  0.25],
        [ 0.25,  0.85,  0.40,  0.90],
        [-0.15, -1.05, -0.55, -0.35],
        [ 0.15,  0.25,  0.15,  1.25],
        [ 0.70,  0.75,  0.25,  0.20],
        [ 0.05,  0.35,  1.15,  0.15],
        [-0.30,  0.65,  0.70,  0.45],
        [ 0.65,  0.25,  0.35,  0.75],
        [-0.20, -0.45, -0.20, -0.95],
    ];
    w.b1 = [
        0.10, -0.10, 0.20, -0.05, -0.15, 0.05, 0.0, -0.10, 0.05, -0.05, -0.10, 0.05,
    ];

    let bloom = cfg.dynamic_bloom;
    let odd_target = cfg.params[3].clamp(0.05, 0.95);
    let rolloff_target = cfg.params[2].clamp(0.05, 0.95);
    let formant_target = ((cfg.params[4] + 1.0) * 0.5).clamp(0.05, 0.95);
    let body_target = cfg.body_mix.clamp(0.08, 0.92);

    // Outputs 0..8: 8 harmonic spectral-envelope bands.
    for band in 0..8 {
        let bf = band as f32 / 7.0; // 0.0 (fundamental) .. 1.0 (upper partials)
        w.b2[band] = logit(cfg.band_targets[band]);
        // Low bands gain warmth at low pitch; upper bands open with loudness + brightness.
        w.w2[band][0] = 0.45 * (1.0 - bf);
        w.w2[band][1] = -0.35 * bf;
        w.w2[band][2] = 0.30 * (1.0 - (bf - 0.35).abs() * 2.0).max(0.0);
        w.w2[band][3] = bloom * (0.25 + 0.85 * bf);
        w.w2[band][4] = bloom * (0.15 + 0.95 * bf * bf);
        w.w2[band][5] = -0.60 * bf;
        w.w2[band][6] = 0.20 + 0.90 * bf;
        w.w2[band][7] = -0.25 * bf;
        w.w2[band][8] = 0.35 * (0.3 + 0.7 * bf);
        w.w2[band][11] = -0.55 * bf;
    }

    // Output 8: spectral rolloff modulation (higher = steeper rolloff / darker).
    w.b2[8] = logit(rolloff_target);
    w.w2[8][3] = -0.45 * bloom;
    w.w2[8][5] = 0.55;
    w.w2[8][6] = -0.70;
    w.w2[8][11] = 0.65;

    // Output 9: odd/even harmonic balance (0.5 = balanced, >0.5 = odd-dominant).
    w.b2[9] = logit(odd_target);
    w.w2[9][0] = 0.18;
    w.w2[9][4] = -0.14;
    w.w2[9][8] = 0.12;

    // Output 10: formant center shift modulation.
    w.b2[10] = logit(formant_target);
    w.w2[10][1] = 0.22;
    w.w2[10][6] = 0.26;
    w.w2[10][0] = -0.18;

    // Output 11: body resonance emphasis.
    w.b2[11] = logit(body_target);
    w.w2[11][2] = 0.30;
    w.w2[11][8] = 0.20;

    // Outputs 12..16: 4 filtered-noise residual band gains (Low, Mid, Presence, Air).
    for nb in 0..DDSP_NOISE_BANDS {
        let out_idx = 12 + nb;
        let hf = nb as f32 / 3.0;
        w.b2[out_idx] = logit(cfg.noise_targets[nb]);
        w.w2[out_idx][3] = 0.45;
        w.w2[out_idx][8] = 0.40;
        w.w2[out_idx][9] = 0.65 * (1.0 - 0.3 * hf);
        w.w2[out_idx][10] = 0.65 * hf;
        w.w2[out_idx][5] = -0.45;
    }

    w
}

// ============================================================================
// Parameter Schema (14 Controls)
// ============================================================================

pub const DDSP_PARAM_SPECS: [ParamSpec; DDSP_PARAM_COUNT] = [
    ParamSpec::new(0, "Expression", "Dynamics", 0.0, 1.0, 0.80, "", false),
    ParamSpec::new(1, "Brightness", "Neural", 0.0, 1.0, 0.62, "", false),
    ParamSpec::new(2, "Harmonic Rolloff", "Harmonics", 0.0, 1.0, 0.36, "", false),
    ParamSpec::new(3, "Odd/Even Balance", "Harmonics", 0.0, 1.0, 0.52, "", false),
    ParamSpec::new(4, "Formant Shift", "Neural", -1.0, 1.0, 0.05, "oct", false),
    ParamSpec::new(5, "Noise Residual", "Noise", 0.0, 1.0, 0.24, "", false),
    ParamSpec::new(6, "Noise Tone", "Noise", 0.0, 1.0, 0.68, "", false),
    ParamSpec::new(7, "Attack", "Envelope", 1.0, 500.0, 38.0, "ms", false),
    ParamSpec::new(8, "Release", "Envelope", 10.0, 2000.0, 210.0, "ms", false),
    ParamSpec::new(9, "Vibrato Depth", "Expr", 0.0, 1.0, 0.32, "", false),
    ParamSpec::new(10, "Vibrato Rate", "Expr", 0.5, 9.0, 5.8, "Hz", false),
    ParamSpec::new(11, "Portamento", "Expr", 0.0, 400.0, 36.0, "ms", false),
    ParamSpec::new(12, "Chamber Reverb", "Space", 0.0, 1.0, 0.28, "", false),
    ParamSpec::new(13, "Master Gain", "Output", 0.0, 1.0, 0.82, "", false),
];

// ============================================================================
// Voice State (64-Harmonic Bank + Pitch-Synchronous Residual Shaper)
// ============================================================================

/// Duration of the `[0, 80 ms]` attack transient window in seconds.
const DDSP_ATTACK_WINDOW_S: f32 = 0.080;

/// Log-spaced harmonic band anchor positions across `1..=64` for interpolating the 8 MLP bands.
const HARMONIC_BAND_ANCHORS: [f32; 8] = [1.0, 2.0, 4.0, 7.5, 13.0, 22.0, 38.0, 64.0];

#[inline]
fn eval_curve_16(curve: &[f32; DDSP_ATTACK_KNOTS], norm_pos: f32) -> f32 {
    let t = norm_pos.clamp(0.0, 1.0);
    let scaled = t * ((DDSP_ATTACK_KNOTS - 1) as f32);
    let i0 = (scaled.floor() as usize).min(DDSP_ATTACK_KNOTS - 2);
    let frac = scaled - (i0 as f32);
    curve[i0] + frac * (curve[i0 + 1] - curve[i0])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EnvStage {
    Off,
    Attack,
    Decay,
    Sustain,
    Release,
}

#[derive(Clone)]
struct DdspVoice {
    active: bool,
    releasing: bool,
    note: u8,
    age: u64,
    velocity: f32,
    current_hz: f32,
    target_hz: f32,
    phase: f32,
    sub_phase: f32,
    vib_phase: f32,
    env: f32,
    env_stage: EnvStage,
    transient_env: f32,
    attack_age_s: f32,
    legato_attack: bool,
    pan_l: f32,
    pan_r: f32,
    control_counter: usize,
    max_k: usize,
    amps: [f32; DDSP_HARMONICS],
    amp_step: [f32; DDSP_HARMONICS],
    mlp_noise_bands: [f32; DDSP_NOISE_BANDS],
    residual_shaper: PitchSyncResidualShaper,
    dc_blocker: SrDcBlocker,
}

impl DdspVoice {
    fn new(sample_rate: f32, voice_index: usize) -> Self {
        // Gentle symmetric stereo spread across the 8 voices.
        let pan = if DDSP_MAX_VOICES <= 1 {
            0.0
        } else {
            let norm = voice_index as f32 / (DDSP_MAX_VOICES - 1) as f32; // 0..1
            (norm * 2.0 - 1.0) * 0.35 // subtle ±35% chamber spread
        };
        let angle = (pan + 1.0) * 0.25 * PI;
        Self {
            active: false,
            releasing: false,
            note: 60,
            age: 0,
            velocity: 0.0,
            current_hz: 261.6256,
            target_hz: 261.6256,
            phase: 0.0,
            sub_phase: 0.0,
            vib_phase: voice_index as f32 * 0.13,
            env: 0.0,
            env_stage: EnvStage::Off,
            transient_env: 0.0,
            attack_age_s: DDSP_ATTACK_WINDOW_S,
            legato_attack: false,
            pan_l: angle.cos(),
            pan_r: angle.sin(),
            control_counter: 0,
            max_k: 0,
            amps: [0.0; DDSP_HARMONICS],
            amp_step: [0.0; DDSP_HARMONICS],
            mlp_noise_bands: [0.5; DDSP_NOISE_BANDS],
            residual_shaper: PitchSyncResidualShaper::new(sample_rate),
            dc_blocker: SrDcBlocker::new(sample_rate, 16.0),
        }
    }

    fn set_sample_rate(&mut self, sr: f32) {
        self.residual_shaper.set_sample_rate(sr);
        self.dc_blocker.set_sample_rate(sr, 16.0);
    }

    fn reset(&mut self, voice_index: usize) {
        self.active = false;
        self.releasing = false;
        self.note = 60;
        self.age = 0;
        self.velocity = 0.0;
        self.current_hz = 261.6256;
        self.target_hz = 261.6256;
        self.phase = 0.0;
        self.sub_phase = 0.0;
        self.vib_phase = voice_index as f32 * 0.13;
        self.env = 0.0;
        self.env_stage = EnvStage::Off;
        self.transient_env = 0.0;
        self.attack_age_s = DDSP_ATTACK_WINDOW_S;
        self.legato_attack = false;
        self.control_counter = 0;
        self.max_k = 0;
        self.amps = [0.0; DDSP_HARMONICS];
        self.amp_step = [0.0; DDSP_HARMONICS];
        self.mlp_noise_bands = [0.5; DDSP_NOISE_BANDS];
        self.residual_shaper.clear();
        self.dc_blocker.clear();
    }

    fn trigger(&mut self, note: u8, velocity: f32, age: u64, legato: bool) {
        let hz = midi_note_to_hz(note as f32).clamp(20.0, 12_000.0);
        self.note = note;
        self.age = age;
        self.velocity = velocity.clamp(0.05, 1.0);
        self.target_hz = hz;
        self.releasing = false;
        self.control_counter = 0; // force immediate MLP update on next sample

        if legato && self.active && self.env > 0.02 {
            // Smooth legato transition: keep phase & envelope continuous, attenuated transient refresh.
            self.env_stage = EnvStage::Attack;
            self.transient_env = self.transient_env.max(0.30 * self.velocity);
            self.attack_age_s = 0.045;
            self.legato_attack = true;
        } else {
            self.active = true;
            self.current_hz = hz;
            self.phase = 0.0;
            self.sub_phase = 0.0;
            self.env = 0.0;
            self.env_stage = EnvStage::Attack;
            self.transient_env = self.velocity;
            self.attack_age_s = 0.0;
            self.legato_attack = false;
            self.amps = [0.0; DDSP_HARMONICS];
            self.amp_step = [0.0; DDSP_HARMONICS];
        }
    }

    fn release(&mut self) {
        if self.active {
            self.releasing = true;
            self.env_stage = EnvStage::Release;
        }
    }

    /// Interpolate the 8-band MLP spectral envelope at harmonic index `k` (1-indexed)
    /// with optional formant shift.
    #[inline]
    fn sample_spectral_band(bands: &[f32; 8], k_eff: f32) -> f32 {
        if k_eff <= HARMONIC_BAND_ANCHORS[0] {
            return bands[0];
        }
        if k_eff >= HARMONIC_BAND_ANCHORS[7] {
            return bands[7];
        }
        for i in 0..7 {
            let a = HARMONIC_BAND_ANCHORS[i];
            let b = HARMONIC_BAND_ANCHORS[i + 1];
            if k_eff <= b {
                let t = (k_eff - a) / (b - a);
                return bands[i] + t * (bands[i + 1] - bands[i]);
            }
        }
        bands[7]
    }

    /// Control-rate update (runs every `DDSP_CONTROL_STRIDE = 32` samples):
    /// evaluates the `4 -> 12 -> 16` MLP decoder and computes anti-aliased harmonic & noise ramps.
    fn update_control_rate(
        &mut self,
        decoder: &mut DdspMlpDecoder,
        tilt_pp_to_ff: &[f32; DDSP_TILT_BANDS],
        sr: f32,
        f0_hz: f32,
        expression: f32,
        brightness: f32,
        rolloff_param: f32,
        odd_even_param: f32,
        formant_shift_oct: f32,
        plucked: bool,
        is_trained_flagship: bool,
    ) {
        // Normalize pitch over MIDI 24..108 (~32.7 Hz .. ~4186 Hz)
        let midi_est = 69.0 + 12.0 * (f0_hz / 440.0).max(1e-4).log2();
        let pitch_norm = ((midi_est - 24.0) / 84.0).clamp(0.0, 1.0);

        // Loudness combines envelope, velocity, and expression.
        let loudness = (self.env * self.velocity * (0.25 + 0.75 * expression)).clamp(0.0, 1.0);

        // For plucked presets, brightness naturally decays with the envelope.
        let eff_brightness = if plucked {
            (brightness * (0.25 + 0.75 * self.env)).clamp(0.0, 1.0)
        } else {
            brightness
        };

        let mlp_loud = if is_trained_flagship {
            (0.55 + 0.25 * loudness).clamp(0.0, 1.0)
        } else {
            loudness
        };
        let mlp_out = decoder.eval([pitch_norm, mlp_loud, expression, eff_brightness]);

        let mut bands = [0.0_f32; 8];
        bands.copy_from_slice(&mlp_out[0..8]);
        if is_trained_flagship {
            // Prevent low-loudness fundamental collapse relative to H2 on trained MLPs.
            bands[0] = bands[0].max(0.50 * bands[1]).max(0.45);
        }

        // Blend user macro controls with neural decoder outputs.
        // For M1-trained flagship presets (0..=3), the MLP bands already encode natural
        // instrument spectral slope, so apply a gentle trim + monotonic dynamic bloom
        // rather than double-applying full rolloff.
        let dyn_norm = (0.65 * loudness + 0.35 * eff_brightness).clamp(0.0, 1.0);
        let rolloff = (0.55 * rolloff_param + 0.45 * mlp_out[8]).clamp(0.0, 1.0);
        let rolloff_exp = if is_trained_flagship {
            ((0.45 + 2.35 * rolloff) * 0.43 + (0.65 - dyn_norm) * 0.95).clamp(0.20, 2.30)
        } else {
            0.45 + 2.35 * rolloff // 0.45 (bright) .. 2.80 (warm/dark)
        };
        let odd_even = (0.60 * odd_even_param + 0.40 * mlp_out[9]).clamp(0.0, 1.0);
        let formant_scale = 2.0_f32.powf(-(formant_shift_oct + (mlp_out[10] - 0.5) * 0.5));

        let nyq_limit = NYQUIST_CLAMP_RATIO * sr;
        let nyq_taper_start = NYQUIST_TAPER_START * sr;
        let nyq_taper_span = (nyq_limit - nyq_taper_start).max(1.0);

        // Strict Nyquist clamping: only harmonics with k * f0 < 0.45 * sr are active.
        let max_k = if f0_hz > 1.0 {
            let limit_k = ((nyq_limit / f0_hz).floor() as i32).clamp(0, DDSP_HARMONICS as i32);
            let mut k_cap = limit_k as usize;
            while k_cap > 0 && (k_cap as f32) * f0_hz >= nyq_limit {
                k_cap -= 1;
            }
            k_cap
        } else {
            0
        };
        self.max_k = max_k;

        let mut target_amps = [0.0_f32; DDSP_HARMONICS];
        let mut energy_sq = 0.0_f32;

        // Odd/even balance weights (0.5 = equal, 1.0 = strong odd, 0.0 = strong even).
        let odd_w = 0.45 + 1.10 * odd_even;
        let even_w = 1.55 - 1.10 * odd_even;

        for idx in 0..max_k {
            let k = (idx + 1) as f32;
            let partial_hz = k * f0_hz;
            if partial_hz >= nyq_limit {
                target_amps[idx] = 0.0;
                continue;
            }

            // Smooth anti-aliasing taper between 0.40 * sr and 0.45 * sr.
            let nyq_gain = if partial_hz > nyq_taper_start {
                ((nyq_limit - partial_hz) / nyq_taper_span).clamp(0.0, 1.0)
            } else {
                1.0
            };

            let k_eff = (k * formant_scale).clamp(1.0, 64.0);
            let band_g = Self::sample_spectral_band(&bands, k_eff);
            let tilt_g = k.powf(-rolloff_exp);

            // Dynamic pp-to-ff spectral tilt bloom (log-spaced across 1..=64, strictly Nyquist-clamped).
            let tilt_pos = (k.log2() / 6.0).clamp(0.0, 1.0);
            let tilt_db = eval_curve_16(tilt_pp_to_ff, tilt_pos);
            let applied_db = ((dyn_norm - 0.45) * tilt_db).clamp(-18.0, 18.0);
            let dyn_tilt_g = 10.0_f32.powf(applied_db * 0.05);

            let parity_g = if idx == 0 {
                1.0
            } else if (idx + 1) % 2 == 1 {
                odd_w
            } else {
                even_w
            };

            let a = if is_trained_flagship && partial_hz > 4_600.0 {
                let u = (partial_hz - 4_600.0) / 1_000.0;
                let u2 = u * u;
                let air_g = 1.0 / (1.0 + u2 * u2);
                (band_g * tilt_g * dyn_tilt_g * parity_g * nyq_gain * air_g).max(0.0)
            } else {
                (band_g * tilt_g * dyn_tilt_g * parity_g * nyq_gain).max(0.0)
            };
            target_amps[idx] = a;
            energy_sq += a * a;
        }

        // Normalize spectral energy so dynamic loudness & preset changes remain level-balanced.
        let norm = if energy_sq > 1e-8 {
            1.0 / energy_sq.sqrt().max(0.65)
        } else {
            0.0
        };
        let inv_stride = 1.0 / (DDSP_CONTROL_STRIDE as f32);
        let first_tick = self.env < 1e-4;

        for idx in 0..DDSP_HARMONICS {
            let tgt = if idx < max_k {
                target_amps[idx] * norm
            } else {
                0.0
            };
            if first_tick {
                self.amps[idx] = tgt;
                self.amp_step[idx] = 0.0;
            } else {
                self.amp_step[idx] = (tgt - self.amps[idx]) * inv_stride;
            }
        }

        self.mlp_noise_bands.copy_from_slice(&mlp_out[12..16]);
    }
}

// ============================================================================
// SympDdspEngine — Main Real-Time Neural-Physical DDSP Instrument
// ============================================================================

/// Real-Time `#![no_std]` Neural-Physical DDSP Synthesizer implementing [`SympInstrument`].
#[derive(Clone)]
pub struct SympDdspEngine {
    sample_rate: f32,
    preset: DdspPreset,
    cfg: PresetConfig,
    v2_profile: DdspV2Profile,
    res_params: ResidualShaperParams,
    decoder: DdspMlpDecoder,
    voices: [DdspVoice; DDSP_MAX_VOICES],
    voice_age_counter: u64,
    rng: DetRng,
    body_ir_l: BodyIrConvolver,
    body_ir_r: BodyIrConvolver,
    chamber: FdnSpace,
    saturator_l: Adaa1Tanh,
    saturator_r: Adaa1Tanh,

    // Raw automatable parameter storage (exact round-trip for get_param/set_param)
    params: [f32; DDSP_PARAM_COUNT],

    // Expressive MIDI state
    pitch_bend_semi: f32,
    cc1_mod: f32,
    cc11_expr: f32,
    aftertouch: f32,
    sustain_pedal: bool,
    held_mask: [bool; DDSP_MAX_VOICES],

    // Per-sample smoothers for continuous acoustic response
    expr_sm: Smoother,
    bright_sm: Smoother,
    rolloff_sm: Smoother,
    odd_even_sm: Smoother,
    formant_sm: Smoother,
    noise_amt_sm: Smoother,
    noise_tone_sm: Smoother,
    chamber_sm: Smoother,
    gain_sm: Smoother,
}

fn res_params_from_acoustic(prof: &AcousticTargetProfile) -> ResidualShaperParams {
    ResidualShaperParams {
        sustain_floor_db: prof.residual_sustain_db.clamp(-60.0, -35.0),
        transient_gain: prof.residual_transient_gain,
        k_max: prof.residual_k_max,
        ceiling_hz: prof.residual_lowpass_hz.clamp(200.0, 4_600.0),
        mod_depth: prof.residual_mod_depth,
        q: 0.78,
    }
}

impl SympDdspEngine {
    /// Create a new `SympDdspEngine` at `sample_rate` initialized to `preset`.
    pub fn new(sample_rate: f32, preset: DdspPreset) -> Self {
        let sr = sample_rate.max(8000.0);
        let cfg = preset_config(preset);
        let v2_profile = DdspV2Profile::from_preset(preset);
        let prof = ddsp_preset_profile(preset.index());
        let res_params = res_params_from_acoustic(prof);
        let voices = core::array::from_fn(|i| DdspVoice::new(sr, i));
        let p = cfg.params;
        let ir_slice = v2_profile.body_ir_slice();
        let body_ir_l = BodyIrConvolver::with_ir_48k(ir_slice, sr);
        let body_ir_r = BodyIrConvolver::with_ir_48k(ir_slice, sr);

        Self {
            sample_rate: sr,
            preset,
            cfg,
            v2_profile,
            res_params,
            decoder: DdspMlpDecoder::new(v2_profile.weights),
            voices,
            voice_age_counter: 0,
            rng: DetRng::new(0x594D_5044_4453_5001),
            body_ir_l,
            body_ir_r,
            chamber: FdnSpace::new(sr),
            saturator_l: Adaa1Tanh::new(),
            saturator_r: Adaa1Tanh::new(),
            params: p,
            pitch_bend_semi: 0.0,
            cc1_mod: 0.0,
            cc11_expr: 1.0,
            aftertouch: 0.0,
            sustain_pedal: false,
            held_mask: [false; DDSP_MAX_VOICES],
            expr_sm: Smoother::new(p[0], 5.0, sr),
            bright_sm: Smoother::new(p[1], 8.0, sr),
            rolloff_sm: Smoother::new(p[2], 10.0, sr),
            odd_even_sm: Smoother::new(p[3], 10.0, sr),
            formant_sm: Smoother::new(p[4], 12.0, sr),
            noise_amt_sm: Smoother::new(p[5], 8.0, sr),
            noise_tone_sm: Smoother::new(p[6], 10.0, sr),
            chamber_sm: Smoother::new(p[12], 15.0, sr),
            gain_sm: Smoother::new(p[13], 6.0, sr),
        }
    }

    /// Currently active factory preset.
    #[inline]
    pub fn current_preset(&self) -> DdspPreset {
        self.preset
    }

    /// Read-only access to the active control-rate MLP decoder.
    #[inline]
    pub fn mlp_decoder(&self) -> &DdspMlpDecoder {
        &self.decoder
    }

    /// Read-only access to the active v2 neural-physical profile.
    #[inline]
    pub fn v2_profile(&self) -> &DdspV2Profile {
        &self.v2_profile
    }

    /// Hot-swap externally trained `.sympddsp` MLP weights (strict 0-alloc, RT-safe).
    #[inline]
    pub fn load_mlp_weights(&mut self, weights: DdspMlpWeights) {
        self.decoder.set_weights(weights);
        self.v2_profile.weights = weights;
    }

    /// Parse and install a v2 `.sympddsp` (`b"SDD2"`) bundle directly onto the engine (0-alloc).
    pub fn load_sympddsp_v2_bytes(&mut self, bytes: &[u8]) -> Result<(), DdspWeightError> {
        let mut parsed = DdspV2Profile::zeroed();
        parse_sympddsp_v2_into(bytes, &mut parsed)?;
        self.v2_profile = parsed;
        self.decoder.set_weights(parsed.weights);
        self.res_params.ceiling_hz = parsed.residual_lowpass_hz.clamp(200.0, 4_600.0);
        let ir = self.v2_profile.body_ir_slice();
        self.body_ir_l.load_ir_48k(ir, self.sample_rate);
        self.body_ir_r.load_ir_48k(ir, self.sample_rate);
        self.body_ir_l.clear();
        self.body_ir_r.clear();
        Ok(())
    }

    /// Parse and install a `.sympddsp` binary buffer (`b"SDDS"` v1 or `b"SDD2"` v2) with auto-dispatch.
    ///
    /// Loading a v1 `SDDS` blob installs the v1 `DdspMlpWeights` and keeps the active
    /// preset's calibrated attack/tilt/body-IR profile intact.
    pub fn load_sympddsp_bytes(&mut self, bytes: &[u8]) -> Result<(), DdspWeightError> {
        if bytes.len() >= 4 && bytes[0..4] == SYMPDDSP_V2_MAGIC {
            self.load_sympddsp_v2_bytes(bytes)
        } else {
            let w = parse_sympddsp_weights(bytes)?;
            self.decoder.set_weights(w);
            self.v2_profile.weights = w;
            Ok(())
        }
    }

    /// Highest currently active harmonic index across all voices (useful for telemetry & testing).
    pub fn max_active_harmonic(&self) -> usize {
        let mut m = 0usize;
        for v in &self.voices {
            if v.active && v.max_k > m {
                m = v.max_k;
            }
        }
        m
    }

    fn apply_preset(&mut self, preset: DdspPreset) {
        self.preset = preset;
        self.cfg = preset_config(preset);
        self.v2_profile = DdspV2Profile::from_preset(preset);
        let prof = ddsp_preset_profile(preset.index());
        self.res_params = res_params_from_acoustic(prof);
        self.decoder.set_weights(self.v2_profile.weights);
        let ir = self.v2_profile.body_ir_slice();
        self.body_ir_l.load_ir_48k(ir, self.sample_rate);
        self.body_ir_r.load_ir_48k(ir, self.sample_rate);
        self.body_ir_l.clear();
        self.body_ir_r.clear();
        self.params = self.cfg.params;
        self.expr_sm.set_target(self.params[0]);
        self.bright_sm.set_target(self.params[1]);
        self.rolloff_sm.set_target(self.params[2]);
        self.odd_even_sm.set_target(self.params[3]);
        self.formant_sm.set_target(self.params[4]);
        self.noise_amt_sm.set_target(self.params[5]);
        self.noise_tone_sm.set_target(self.params[6]);
        self.chamber_sm.set_target(self.params[12]);
        self.gain_sm.set_target(self.params[13]);
    }

    fn handle_note_on(&mut self, note: u8, velocity: f32) {
        self.voice_age_counter = self.voice_age_counter.wrapping_add(1);
        let age = self.voice_age_counter;

        if !self.cfg.polyphonic {
            // Expressive monophonic/legato mode on voice 0 (quiet any stray poly voices).
            for idx in 1..DDSP_MAX_VOICES {
                if self.voices[idx].active {
                    self.voices[idx].release();
                    self.held_mask[idx] = false;
                }
            }
            let legato = self.voices[0].active && !self.voices[0].releasing;
            self.voices[0].trigger(note, velocity, age, legato);
            self.held_mask[0] = true;
            return;
        }

        // Polyphonic voice allocation:
        // 1) Re-use voice already playing the same MIDI note
        // 2) First inactive voice
        // 3) Quietest releasing voice
        // 4) Oldest active voice
        let mut chosen = None;
        for i in 0..DDSP_MAX_VOICES {
            if self.voices[i].active && self.voices[i].note == note {
                chosen = Some(i);
                break;
            }
        }
        if chosen.is_none() {
            for i in 0..DDSP_MAX_VOICES {
                if !self.voices[i].active {
                    chosen = Some(i);
                    break;
                }
            }
        }
        if chosen.is_none() {
            let mut best_env = f32::INFINITY;
            for i in 0..DDSP_MAX_VOICES {
                if self.voices[i].releasing && self.voices[i].env < best_env {
                    best_env = self.voices[i].env;
                    chosen = Some(i);
                }
            }
        }
        let idx = chosen.unwrap_or_else(|| {
            let mut oldest_idx = 0;
            let mut oldest_age = u64::MAX;
            for i in 0..DDSP_MAX_VOICES {
                if self.voices[i].age < oldest_age {
                    oldest_age = self.voices[i].age;
                    oldest_idx = i;
                }
            }
            oldest_idx
        });

        self.voices[idx].trigger(note, velocity, age, false);
        self.held_mask[idx] = true;
    }

    fn handle_note_off(&mut self, note: u8) {
        for i in 0..DDSP_MAX_VOICES {
            if self.voices[i].active && self.voices[i].note == note {
                self.held_mask[i] = false;
                if !self.sustain_pedal {
                    self.voices[i].release();
                }
            }
        }
    }

    fn handle_event(&mut self, kind: SympEventKind) {
        match kind {
            SympEventKind::NoteOn { note, velocity } => {
                if velocity <= 1e-4 {
                    self.handle_note_off(note);
                } else {
                    self.handle_note_on(note, velocity);
                }
            }
            SympEventKind::NoteOff { note } => {
                self.handle_note_off(note);
            }
            SympEventKind::PitchBend { semitones } => {
                self.pitch_bend_semi = semitones.clamp(-24.0, 24.0);
            }
            SympEventKind::ControlChange { cc, value } => {
                let v = value.clamp(0.0, 1.0);
                match cc {
                    1 => self.cc1_mod = v,
                    7 => {
                        self.params[13] = v;
                        self.gain_sm.set_target(v);
                    }
                    11 => {
                        self.cc11_expr = v;
                    }
                    64 => {
                        let down = v >= 0.5;
                        if self.sustain_pedal && !down {
                            for i in 0..DDSP_MAX_VOICES {
                                if self.voices[i].active && !self.held_mask[i] {
                                    self.voices[i].release();
                                }
                            }
                        }
                        self.sustain_pedal = down;
                    }
                    74 => {
                        self.params[1] = v;
                        self.bright_sm.set_target(v);
                    }
                    _ => {}
                }
            }
            SympEventKind::ChannelPressure { pressure } => {
                self.aftertouch = pressure.clamp(0.0, 1.0);
            }
            SympEventKind::ParamSet { id, norm } => {
                // Map shared ParamId to the closest DDSP parameter.
                let idx = id.index().min(DDSP_PARAM_COUNT - 1);
                let spec = DDSP_PARAM_SPECS[idx];
                let mapped = spec.min + norm.clamp(0.0, 1.0) * (spec.max - spec.min);
                self.set_param(spec.id, mapped);
            }
            _ => {}
        }
    }
}

impl SympInstrument for SympDdspEngine {
    fn instrument_id(&self) -> &'static str {
        "org.symp.ddsp_neural"
    }

    fn display_name(&self) -> &'static str {
        "SYMP Neural-Physical DDSP"
    }

    fn category(&self) -> &'static str {
        "Acoustic"
    }

    fn param_specs(&self) -> &'static [ParamSpec] {
        &DDSP_PARAM_SPECS
    }

    fn get_param(&self, id: u32) -> f32 {
        let idx = id as usize;
        if idx < DDSP_PARAM_COUNT {
            self.params[idx]
        } else {
            0.0
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let idx = id as usize;
        if idx >= DDSP_PARAM_COUNT {
            return;
        }
        let clamped = DDSP_PARAM_SPECS[idx].clamp(value);
        self.params[idx] = clamped;
        match idx {
            0 => self.expr_sm.set_target(clamped),
            1 => self.bright_sm.set_target(clamped),
            2 => self.rolloff_sm.set_target(clamped),
            3 => self.odd_even_sm.set_target(clamped),
            4 => self.formant_sm.set_target(clamped),
            5 => self.noise_amt_sm.set_target(clamped),
            6 => self.noise_tone_sm.set_target(clamped),
            12 => self.chamber_sm.set_target(clamped),
            13 => self.gain_sm.set_target(clamped),
            _ => {}
        }
    }

    fn preset_count(&self) -> usize {
        DDSP_PRESET_COUNT
    }

    fn preset_meta(&self, index: usize) -> PresetMeta {
        DdspPreset::from_index(index).meta()
    }

    fn load_preset(&mut self, index: usize) {
        self.apply_preset(DdspPreset::from_index(index));
    }

    fn set_sample_rate(&mut self, sr: f32) {
        let sr = sr.max(8000.0);
        self.sample_rate = sr;
        for v in &mut self.voices {
            v.set_sample_rate(sr);
        }
        let ir = self.v2_profile.body_ir_slice();
        self.body_ir_l.load_ir_48k(ir, sr);
        self.body_ir_r.load_ir_48k(ir, sr);
        self.chamber = FdnSpace::new(sr);
        self.expr_sm.set_time_ms(5.0, sr);
        self.bright_sm.set_time_ms(8.0, sr);
        self.rolloff_sm.set_time_ms(10.0, sr);
        self.odd_even_sm.set_time_ms(10.0, sr);
        self.formant_sm.set_time_ms(12.0, sr);
        self.noise_amt_sm.set_time_ms(8.0, sr);
        self.noise_tone_sm.set_time_ms(10.0, sr);
        self.chamber_sm.set_time_ms(15.0, sr);
        self.gain_sm.set_time_ms(6.0, sr);
    }

    fn reset(&mut self) {
        for (i, v) in self.voices.iter_mut().enumerate() {
            v.reset(i);
        }
        self.voice_age_counter = 0;
        self.rng = DetRng::new(0x594D_5044_4453_5001);
        self.body_ir_l.clear();
        self.body_ir_r.clear();
        self.chamber.clear();
        self.saturator_l.clear();
        self.saturator_r.clear();
        self.pitch_bend_semi = 0.0;
        self.cc1_mod = 0.0;
        self.cc11_expr = 1.0;
        self.aftertouch = 0.0;
        self.sustain_pedal = false;
        self.held_mask = [false; DDSP_MAX_VOICES];
        self.expr_sm.reset(self.params[0]);
        self.bright_sm.reset(self.params[1]);
        self.rolloff_sm.reset(self.params[2]);
        self.odd_even_sm.reset(self.params[3]);
        self.formant_sm.reset(self.params[4]);
        self.noise_amt_sm.reset(self.params[5]);
        self.noise_tone_sm.reset(self.params[6]);
        self.chamber_sm.reset(self.params[12]);
        self.gain_sm.reset(self.params[13]);
    }

    fn process(&mut self, events: &[SympEvent], out_l: &mut [f32], out_r: &mut [f32]) {
        let len = out_l.len().min(out_r.len());
        if len == 0 {
            return;
        }

        let sr = self.sample_rate;
        let inv_sr = 1.0 / sr;

        // Precompute sample-rate-invariant envelope & glide coefficients for this block.
        let atk_s = (self.params[7] * 0.001).max(0.001);
        let rel_s = (self.params[8] * 0.001).max(0.010);
        let dec_s = (self.cfg.decay_ms * 0.001).max(0.020);
        let trans_s = (self.cfg.transient_ms * 0.001).max(0.005);

        let atk_coeff = 1.0 - sr_decay(atk_s * 0.35, sr);
        let dec_coeff = sr_decay(dec_s * 0.45, sr);
        let rel_coeff = sr_decay(rel_s * 0.35, sr);
        let trans_coeff = sr_decay(trans_s, sr);

        let porta_s = self.params[11] * 0.001;
        let glide_coeff = if porta_s < 1e-4 {
            1.0
        } else {
            1.0 - sr_decay(porta_s * 0.35, sr)
        };

        let vib_rate = self.params[10];
        let vib_depth_base = self.params[9];
        let body_mix = self.cfg.body_mix;
        let sustain_lvl = self.cfg.sustain;
        let plucked = self.cfg.plucked;
        let trans_boost = self.cfg.transient_boost;
        let poly_scale = if self.cfg.polyphonic { 0.46 } else { 0.72 };
        let is_trained_flagship = self.preset.index() <= 3;
        let res_params = self.res_params;
        let v2_attack_pitch = self.v2_profile.attack_pitch_cents;
        let v2_attack_burst = self.v2_profile.attack_noise_burst;
        let v2_attack_sub = self.v2_profile.attack_subharmonic;
        let v2_tilt = self.v2_profile.tilt_pp_to_ff;

        let mut ev_idx = 0usize;

        for i in 0..len {
            while ev_idx < events.len() && (events[ev_idx].sample_offset as usize) <= i {
                self.handle_event(events[ev_idx].kind);
                ev_idx += 1;
            }

            let expr = (self.expr_sm.next() * self.cc11_expr + 0.18 * self.aftertouch).clamp(0.0, 1.0);
            let bright = (self.bright_sm.next() + 0.15 * self.aftertouch).clamp(0.0, 1.0);
            let rolloff = self.rolloff_sm.next();
            let odd_even = self.odd_even_sm.next();
            let formant_oct = self.formant_sm.next();
            let noise_amt = self.noise_amt_sm.next();
            let noise_tone = self.noise_tone_sm.next();
            let chamber_mix = self.chamber_sm.next();
            let master_gain = self.gain_sm.next();

            let bend_ratio = 2.0_f32.powf(self.pitch_bend_semi / 12.0);
            let vib_depth_semi = (vib_depth_base + 0.45 * self.cc1_mod + 0.25 * self.aftertouch)
                .clamp(0.0, 1.0)
                * 0.42;

            let mut sum_l = 0.0_f32;
            let mut sum_r = 0.0_f32;

            for v in &mut self.voices {
                if !v.active {
                    continue;
                }

                // 1) Amplitude envelope + attack transient
                match v.env_stage {
                    EnvStage::Off => {
                        v.active = false;
                        continue;
                    }
                    EnvStage::Attack => {
                        v.env += atk_coeff * (1.02 - v.env);
                        if v.env >= 1.0 {
                            v.env = 1.0;
                            v.env_stage = EnvStage::Decay;
                        }
                    }
                    EnvStage::Decay => {
                        v.env = sustain_lvl + dec_coeff * (v.env - sustain_lvl);
                        if plucked && v.env < 0.0004 {
                            v.env = 0.0;
                            v.active = false;
                            v.env_stage = EnvStage::Off;
                            continue;
                        }
                        if !plucked && (v.env - sustain_lvl).abs() < 1e-4 {
                            v.env = sustain_lvl;
                            v.env_stage = EnvStage::Sustain;
                        }
                    }
                    EnvStage::Sustain => {
                        v.env = sustain_lvl;
                    }
                    EnvStage::Release => {
                        v.env *= rel_coeff;
                        if v.env < 0.0003 {
                            v.env = 0.0;
                            v.active = false;
                            v.env_stage = EnvStage::Off;
                            continue;
                        }
                    }
                }
                v.transient_env *= trans_coeff;

                // 2) [0, 80 ms] Attack pitch-glide, burst & subharmonic curves (strictly 0 by 80 ms)
                let (attack_cents, attack_burst, attack_sub) = if v.attack_age_s < DDSP_ATTACK_WINDOW_S {
                    let t_norm = (v.attack_age_s / DDSP_ATTACK_WINDOW_S).clamp(0.0, 1.0);
                    let leg_scale = if v.legato_attack { 0.25 } else { 1.0 };
                    let tail_fade = ((1.0 - t_norm) * 4.0).clamp(0.0, 1.0);
                    let c = eval_curve_16(&v2_attack_pitch, t_norm) * leg_scale;
                    let b = eval_curve_16(&v2_attack_burst, t_norm) * leg_scale * tail_fade;
                    let s = eval_curve_16(&v2_attack_sub, t_norm) * leg_scale;
                    v.attack_age_s += inv_sr;
                    (c, b, s)
                } else {
                    (0.0, 0.0, 0.0)
                };

                // 3) Pitch glide + expressive vibrato + attack pitch scoop
                v.current_hz += glide_coeff * (v.target_hz - v.current_hz);
                v.vib_phase += vib_rate * inv_sr;
                if v.vib_phase >= 1.0 {
                    v.vib_phase -= 1.0;
                }
                let vib_lfo = (v.vib_phase * TAU).sin();
                let vib_ratio = 2.0_f32.powf((vib_lfo * vib_depth_semi) / 12.0);
                let atk_ratio = 2.0_f32.powf(attack_cents / 1200.0);
                let f0 = (v.current_hz * bend_ratio * vib_ratio * atk_ratio).clamp(20.0, sr * 0.44);

                // 4) Control-rate MLP inference every 32 samples
                if v.control_counter == 0 {
                    v.update_control_rate(
                        &mut self.decoder,
                        &v2_tilt,
                        sr,
                        f0,
                        expr,
                        bright,
                        rolloff,
                        odd_even,
                        formant_oct,
                        plucked,
                        is_trained_flagship,
                    );
                    v.control_counter = DDSP_CONTROL_STRIDE;
                }
                v.control_counter -= 1;

                // 5) 64-Harmonic Anti-Aliased Additive Oscillator Bank + Startup Subharmonic (>= 20 Hz)
                v.phase += f0 * inv_sr;
                if v.phase >= 1.0 {
                    v.phase -= 1.0;
                }
                let (s1, c1) = (v.phase * TAU).sin_cos();
                let mut s = s1;
                let mut c = c1;
                let mut harm_sum = 0.0_f32;
                let max_k = v.max_k;

                for k in 0..max_k {
                    let a = v.amps[k] + v.amp_step[k];
                    v.amps[k] = a;
                    harm_sum += a * s;
                    let ns = s * c1 + c * s1;
                    let nc = c * c1 - s * s1;
                    s = ns;
                    c = nc;
                }
                for k in max_k..DDSP_HARMONICS {
                    v.amps[k] = 0.0;
                    v.amp_step[k] = 0.0;
                }

                let sub_f0 = (0.5 * f0).clamp(20.0, sr * 0.44);
                v.sub_phase += sub_f0 * inv_sr;
                if v.sub_phase >= 1.0 {
                    v.sub_phase -= 1.0;
                }
                if attack_sub > 1e-5 && max_k > 0 {
                    harm_sum += attack_sub * v.amps[0] * (v.sub_phase * TAU).sin();
                }

                // 6) Pitch-Synchronous 24 dB/oct Residual Shaper (<= -35 dB sustain floor, no 6.8 kHz hiss)
                let dyn_gain = v.env * v.velocity * (0.20 + 0.80 * expr);
                let fund_rms = (v.amps[0] * dyn_gain * 0.7071).abs();
                let eff_trans = (v.transient_env * (0.65 + 0.55 * trans_boost)
                    + attack_burst * 0.45 * v.velocity)
                    .clamp(0.0, 2.0);
                let white = self.rng.next_bipolar();
                let noise_sig = v.residual_shaper.process_ddsp_bands(
                    white,
                    f0,
                    v.phase * TAU,
                    fund_rms,
                    eff_trans,
                    v.mlp_noise_bands,
                    noise_tone,
                    noise_amt,
                    &res_params,
                    sr,
                );

                let raw = harm_sum * dyn_gain + noise_sig;
                let shaped = v.dc_blocker.process(raw);

                sum_l += shaped * v.pan_l;
                sum_r += shaped * v.pan_r;
            }

            // Dual L/R Body IR Convolution (512-tap minimum-phase) + Soft Saturator + FDN Space
            let pre_l = sum_l * poly_scale * 1.15;
            let pre_r = sum_r * poly_scale * 1.15;
            let ir_l = self.body_ir_l.process_sample(pre_l);
            let ir_r = self.body_ir_r.process_sample(pre_r);
            let ir_w = (body_mix * 0.45).clamp(0.10, 0.35);
            let body_l = pre_l * (1.0 - ir_w) + ir_l * ir_w;
            let body_r = pre_r * (1.0 - ir_w) + ir_r * ir_w;

            let dry_l = self.saturator_l.process(body_l) * 0.88;
            let dry_r = self.saturator_r.process(body_r) * 0.88;
            let mono_send = 0.5 * (dry_l + dry_r);
            let (wet_l, wet_r) = self.chamber.process(mono_send);

            let out_sample_l = (dry_l * (1.0 - 0.45 * chamber_mix) + wet_l * chamber_mix) * master_gain;
            let out_sample_r = (dry_r * (1.0 - 0.45 * chamber_mix) + wet_r * chamber_mix) * master_gain;

            out_l[i] = soft_limit(out_sample_l);
            out_r[i] = soft_limit(out_sample_r);
        }

        // Process any trailing events aligned to the end of the block.
        while ev_idx < events.len() {
            self.handle_event(events[ev_idx].kind);
            ev_idx += 1;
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
    fn ddsp_engine_is_send_and_trait_surface_is_clean() {
        fn assert_send<T: Send>() {}
        assert_send::<SympDdspEngine>();

        let mut eng = SympDdspEngine::new(48_000.0, DdspPreset::SoloViolinNeural);
        assert_eq!(eng.instrument_id(), "org.symp.ddsp_neural");
        assert_eq!(eng.display_name(), "SYMP Neural-Physical DDSP");
        assert_eq!(eng.category(), "Acoustic");
        assert_eq!(eng.param_specs().len(), DDSP_PARAM_COUNT);
        assert_eq!(eng.preset_count(), DDSP_PRESET_COUNT);

        for spec in eng.param_specs() {
            let val = spec.clamp(spec.min + (spec.max - spec.min) * 0.41);
            eng.set_param(spec.id, val);
            let got = eng.get_param(spec.id);
            assert!(
                (got - val).abs() <= 1e-4,
                "Param {} round-trip failed: set={val}, got={got}",
                spec.name
            );
        }
    }

    #[test]
    fn all_12_presets_render_finite_audible_stereo_output() {
        let sr = 48_000.0_f32;
        let mut eng = SympDdspEngine::new(sr, DdspPreset::SoloViolinNeural);
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];

        for (idx, &preset) in DdspPreset::ALL.iter().enumerate() {
            eng.load_preset(idx);
            eng.reset();
            assert_eq!(eng.current_preset(), preset);

            let note = match preset {
                DdspPreset::UprightAcousticBass | DdspPreset::BassClarinetNeural => 45, // A2
                DdspPreset::SoloCelloNeural => 48, // C3
                _ => 64, // E4
            };
            let note_on = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note,
                    velocity: 0.88,
                },
            }];

            let mut peak = 0.0_f32;
            let mut energy_l = 0.0_f32;
            let mut energy_r = 0.0_f32;
            for blk in 0..160 {
                let evs: &[SympEvent] = if blk == 0 { &note_on } else { &[] };
                eng.process(evs, &mut out_l, &mut out_r);
                for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                    assert!(
                        l.is_finite() && r.is_finite(),
                        "Preset {:?} produced non-finite sample",
                        preset
                    );
                    peak = peak.max(l.abs()).max(r.abs());
                    energy_l += l * l;
                    energy_r += r * r;
                }
            }

            let rms_l = (energy_l / (160.0 * 64.0)).sqrt();
            let rms_r = (energy_r / (160.0 * 64.0)).sqrt();
            assert!(
                rms_l > 0.01 && rms_r > 0.01,
                "Preset {:?} too quiet: rms_l={rms_l}, rms_r={rms_r}",
                preset
            );
            assert!(
                peak <= 1.0,
                "Preset {:?} exceeded limiter ceiling: peak={peak}",
                preset
            );
        }
    }

    #[test]
    fn nyquist_anti_aliasing_enforced_at_high_notes_c7_and_c8() {
        let sr = 48_000.0_f32;
        let mut eng = SympDdspEngine::new(sr, DdspPreset::HybridSynthAcoustic);
        // Disable noise & reverb so we inspect the pure additive harmonic bank.
        eng.set_param(5, 0.0);  // Noise Residual = 0
        eng.set_param(12, 0.0); // Chamber Reverb = 0
        eng.set_param(9, 0.0);  // Vibrato Depth = 0
        eng.set_param(2, 0.0);  // Minimum rolloff (brightest harmonics)
        eng.set_param(1, 1.0);  // Maximum brightness
        eng.reset();

        // Test C7 (MIDI 96 ~ 2093.0 Hz) and C8 (MIDI 108 ~ 4186.0 Hz).
        for &note in &[96u8, 108u8] {
            eng.reset();
            let f0 = midi_note_to_hz(note as f32);
            let ev = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note,
                    velocity: 0.95,
                },
            }];
            let mut l = [0.0_f32; 64];
            let mut r = [0.0_f32; 64];
            for blk in 0..32 {
                let evs: &[SympEvent] = if blk == 0 { &ev } else { &[] };
                eng.process(evs, &mut l, &mut r);
                for (&sl, &sr_s) in l.iter().zip(r.iter()) {
                    assert!(sl.is_finite() && sr_s.is_finite());
                }
            }

            let max_k = eng.max_active_harmonic();
            assert!(max_k >= 1, "Expected at least fundamental active at note {note}");
            assert!(
                (max_k as f32) * f0 < NYQUIST_CLAMP_RATIO * sr,
                "Nyquist clamp violated at note {note} (f0={f0} Hz): max_k={max_k}, k*f0={}, limit={}",
                (max_k as f32) * f0,
                NYQUIST_CLAMP_RATIO * sr
            );
            // Verify upper harmonic slots beyond max_k are strictly zeroed.
            for v in &eng.voices {
                if v.active {
                    for k in v.max_k..DDSP_HARMONICS {
                        assert_eq!(
                            v.amps[k], 0.0,
                            "Non-zero upper harmonic amp[{k}] above Nyquist clamp!"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sympddsp_weight_binary_roundtrip_and_validation() {
        let original = preset_mlp_weights(DdspPreset::JazzTrumpetNeural);
        let bytes = original.to_bytes();
        assert_eq!(bytes.len(), SYMPDDSP_BYTE_LEN);

        let parsed = parse_sympddsp_weights(&bytes).expect("valid .sympddsp blob should parse");
        assert_eq!(original, parsed);

        // Verify hot-swapping weights into the engine works and produces identical MLP output.
        let mut dec_a = DdspMlpDecoder::new(original);
        let mut dec_b = DdspMlpDecoder::new(parsed);
        let test_in = [0.62, 0.85, 0.78, 0.71];
        assert_eq!(dec_a.eval(test_in), dec_b.eval(test_in));

        // Reject truncated buffer
        assert_eq!(
            parse_sympddsp_weights(&bytes[..100]),
            Err(DdspWeightError::InvalidLength)
        );

        // Reject bad magic
        let mut bad_magic = bytes;
        bad_magic[0] = b'X';
        assert_eq!(
            parse_sympddsp_weights(&bad_magic),
            Err(DdspWeightError::InvalidMagic)
        );

        // Reject unsupported version
        let mut bad_ver = bytes;
        bad_ver[4] = 99;
        bad_ver[5] = 0;
        assert_eq!(
            parse_sympddsp_weights(&bad_ver),
            Err(DdspWeightError::UnsupportedVersion(99))
        );

        // Reject topology mismatch
        let mut bad_dim = bytes;
        bad_dim[7] = 24;
        assert_eq!(
            parse_sympddsp_weights(&bad_dim),
            Err(DdspWeightError::DimensionMismatch)
        );

        // Reject NaN weight
        let mut nan_blob = bytes;
        let nan_bytes = f32::NAN.to_le_bytes();
        nan_blob[12..16].copy_from_slice(&nan_bytes);
        assert_eq!(
            parse_sympddsp_weights(&nan_blob),
            Err(DdspWeightError::NonFiniteWeight)
        );
    }

    #[test]
    fn polyphonic_guitar_and_zero_audio_thread_allocations() {
        let mut eng = SympDdspEngine::new(48_000.0, DdspPreset::PolyphonicNylonGuitar);
        let mut out_l = [0.0_f32; 64];
        let mut out_r = [0.0_f32; 64];

        let chord = [
            SympEvent { sample_offset: 0, kind: SympEventKind::NoteOn { note: 48, velocity: 0.84 } },
            SympEvent { sample_offset: 4, kind: SympEventKind::NoteOn { note: 55, velocity: 0.80 } },
            SympEvent { sample_offset: 8, kind: SympEventKind::NoteOn { note: 60, velocity: 0.82 } },
            SympEvent { sample_offset: 12, kind: SympEventKind::NoteOn { note: 64, velocity: 0.78 } },
        ];
        let cc = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::ControlChange { cc: 11, value: 0.90 },
        }];

        let mut peak = 0.0_f32;
        let mut energy = 0.0_f32;
        crate::tests::assert_zero_allocs("SympDdspEngine::process", || {
            for blk in 0..240 {
                let evs: &[SympEvent] = match blk {
                    0 => &chord,
                    40 => &cc,
                    _ => &[],
                };
                eng.process(evs, &mut out_l, &mut out_r);
                for (&l, &r) in out_l.iter().zip(out_r.iter()) {
                    assert!(l.is_finite() && r.is_finite());
                    peak = peak.max(l.abs()).max(r.abs());
                    energy += l * l + r * r;
                }
            }
        });

        let rms = (energy / (240.0 * 128.0)).sqrt();
        assert!(rms > 0.015, "Expected audible polyphonic guitar chord, got RMS={rms}");
        assert!(peak <= 1.0, "Limiter violated: peak={peak}");
    }

    #[test]
    fn bit_deterministic_replay_and_sample_rate_invariance() {
        let events = [
            SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn { note: 62, velocity: 0.85 },
            },
            SympEvent {
                sample_offset: 32,
                kind: SympEventKind::ControlChange { cc: 11, value: 0.92 },
            },
        ];

        let mut a = SympDdspEngine::new(48_000.0, DdspPreset::TenorSaxNeural);
        let mut b = SympDdspEngine::new(48_000.0, DdspPreset::TenorSaxNeural);
        let (mut al, mut ar, mut bl, mut br) = ([0.0; 256], [0.0; 256], [0.0; 256], [0.0; 256]);
        a.process(&events, &mut al, &mut ar);
        b.process(&events, &mut bl, &mut br);
        assert_eq!(al, bl);
        assert_eq!(ar, br);

        // Verify 48 kHz vs 96 kHz RMS consistency
        let mut eng48 = SympDdspEngine::new(48_000.0, DdspPreset::SoloViolinNeural);
        let mut eng96 = SympDdspEngine::new(48_000.0, DdspPreset::SoloViolinNeural);
        eng96.set_sample_rate(96_000.0);
        eng96.reset();

        let render_rms = |eng: &mut SympDdspEngine, blocks: usize| -> f32 {
            let mut l = [0.0_f32; 64];
            let mut r = [0.0_f32; 64];
            let mut e = 0.0_f32;
            for blk in 0..blocks {
                let evs: &[SympEvent] = if blk == 0 { &events[..1] } else { &[] };
                eng.process(evs, &mut l, &mut r);
                for &s in &l {
                    assert!(s.is_finite());
                    e += s * s;
                }
            }
            (e / (blocks as f32 * 64.0)).sqrt()
        };

        let rms48 = render_rms(&mut eng48, 180);
        let rms96 = render_rms(&mut eng96, 360);
        let ratio = rms96 / rms48.max(1e-6);
        assert!(
            (0.70..=1.40).contains(&ratio),
            "48k vs 96k RMS drift out of bounds: rms48={rms48}, rms96={rms96}, ratio={ratio}"
        );
    }

    #[test]
    fn sympddsp_v2_bundle_roundtrip_and_auto_dispatch() {
        let profile = DdspV2Profile::from_preset(DdspPreset::SoloViolinNeural);
        let needed = DdspV2Profile::byte_len_for_taps(profile.body_ir_len);
        let mut buf = std::vec![0u8; needed];
        let written = profile.write_bytes(&mut buf).expect("v2 write should succeed");
        assert_eq!(written, needed);
        assert_eq!(&buf[0..4], &SYMPDDSP_V2_MAGIC);

        let mut parsed = DdspV2Profile::zeroed();
        crate::tests::assert_zero_allocs("parse_sympddsp_v2_into", || {
            parse_sympddsp_v2_into(&buf, &mut parsed).expect("v2 parse should succeed");
        });
        assert_eq!(profile.weights, parsed.weights);
        assert_eq!(profile.attack_pitch_cents, parsed.attack_pitch_cents);
        assert_eq!(profile.tilt_pp_to_ff, parsed.tilt_pp_to_ff);
        assert_eq!(profile.body_ir_len, parsed.body_ir_len);
        assert_eq!(profile.body_ir_slice(), parsed.body_ir_slice());

        // Reject invalid tap alignment (not multiple of 4)
        let mut bad_taps = buf.clone();
        bad_taps[6..8].copy_from_slice(&513u16.to_le_bytes());
        assert_eq!(
            parse_sympddsp_v2_into(&bad_taps, &mut parsed),
            Err(DdspWeightError::DimensionMismatch)
        );

        // Reject out-of-range residual_lowpass_hz
        let mut bad_lp = buf.clone();
        let lp_offset = SYMPDDSP_V2_HEADER_LEN + (SYMPDDSP_FLOAT_COUNT + 16 * 4) * 4;
        bad_lp[lp_offset..lp_offset + 4].copy_from_slice(&20_000.0_f32.to_le_bytes());
        assert_eq!(
            parse_sympddsp_v2_into(&bad_lp, &mut parsed),
            Err(DdspWeightError::NonFiniteWeight)
        );

        // Auto-dispatch in load_sympddsp_bytes: v2 SDD2 + v1 SDDS (preserving v2 attack/tilt/IR)
        let mut eng = SympDdspEngine::new(48_000.0, DdspPreset::JazzTrumpetNeural);
        crate::tests::assert_zero_allocs("load_sympddsp_bytes(SDD2)", || {
            eng.load_sympddsp_bytes(&buf)
                .expect("SDD2 auto-dispatch should succeed");
        });
        assert_eq!(eng.v2_profile().body_ir_len, profile.body_ir_len);

        let v1_weights = preset_mlp_weights(DdspPreset::SoloCelloNeural);
        let v1_bytes = v1_weights.to_bytes();
        crate::tests::assert_zero_allocs("load_sympddsp_bytes(SDDS)", || {
            eng.load_sympddsp_bytes(&v1_bytes)
                .expect("SDDS auto-dispatch should succeed");
        });
        assert_eq!(*eng.mlp_decoder().weights(), v1_weights);
        // Active attack/tilt/IR profile stays intact when loading v1 SDDS weights
        assert_eq!(eng.v2_profile().tilt_pp_to_ff, profile.tilt_pp_to_ff);

        // Verify Concert Grand Piano M1 bundle loads via load_sympddsp_v2_bytes and auto-dispatch
        let piano_prof = DdspV2Profile::from_weights_and_profile(
            PIANO_TRAINED_MLP,
            crate::body_ir::grand_piano_acoustic_profile(),
        );
        let piano_len = DdspV2Profile::byte_len_for_taps(piano_prof.body_ir_len);
        let mut piano_bytes = std::vec![0u8; piano_len];
        piano_prof.write_bytes(&mut piano_bytes).expect("piano v2 write");
        crate::tests::assert_zero_allocs("load_sympddsp_v2_bytes(piano)", || {
            eng.load_sympddsp_v2_bytes(&piano_bytes)
                .expect("piano v2 load should succeed");
        });
        assert_eq!(*eng.mlp_decoder().weights(), PIANO_TRAINED_MLP);
        assert_eq!(eng.v2_profile().body_ir_slice(), crate::body_ir::grand_piano_ir_48k());

        // Confirm presets 0..=3 use M1-trained weights while 4..=11 retain distinct analytical profiles
        assert_eq!(preset_mlp_weights(DdspPreset::SoloViolinNeural), VIOLIN_TRAINED_MLP);
        assert_eq!(preset_mlp_weights(DdspPreset::SoloCelloNeural), CELLO_TRAINED_MLP);
        assert_eq!(preset_mlp_weights(DdspPreset::TenorSaxNeural), TENOR_SAX_TRAINED_MLP);
        assert_eq!(preset_mlp_weights(DdspPreset::JazzTrumpetNeural), TRUMPET_TRAINED_MLP);
        assert_ne!(preset_mlp_weights(DdspPreset::ConcertFluteNeural), VIOLIN_TRAINED_MLP);
        assert_ne!(preset_mlp_weights(DdspPreset::BassClarinetNeural), TENOR_SAX_TRAINED_MLP);
    }

    #[test]
    fn prime_block_size_invariance_and_clean_sustain_floor() {
        let sr = 48_000.0_f32;
        let total = 512usize;
        let primes = [1usize, 3, 7, 13, 37, 113, 257, 512];

        let mut ref_eng = SympDdspEngine::new(sr, DdspPreset::SoloViolinNeural);
        let mut ref_l = [0.0_f32; 512];
        let mut ref_r = [0.0_f32; 512];
        let ev = [SympEvent {
            sample_offset: 0,
            kind: SympEventKind::NoteOn {
                note: 69,
                velocity: 0.85,
            },
        }];
        ref_eng.process(&ev, &mut ref_l, &mut ref_r);

        for &bs in &primes {
            let mut eng = SympDdspEngine::new(sr, DdspPreset::SoloViolinNeural);
            let mut out_l = [0.0_f32; 512];
            let mut out_r = [0.0_f32; 512];
            let mut pos = 0;
            while pos < total {
                let n = bs.min(total - pos);
                let blk_ev: &[SympEvent] = if pos == 0 { &ev } else { &[] };
                eng.process(blk_ev, &mut out_l[pos..pos + n], &mut out_r[pos..pos + n]);
                pos += n;
            }
            for i in 0..total {
                assert!(
                    (out_l[i] - ref_l[i]).abs() <= 1e-6
                        && (out_r[i] - ref_r[i]).abs() <= 1e-6,
                    "Prime block size {bs} diverged at sample {i}"
                );
            }
        }

        // Verify sustain residual contribution is <= -35 dB below tonal signal after 200 ms.
        for &preset in &[
            DdspPreset::SoloViolinNeural,
            DdspPreset::SoloCelloNeural,
            DdspPreset::TenorSaxNeural,
            DdspPreset::JazzTrumpetNeural,
        ] {
            let mut eng_clean = SympDdspEngine::new(sr, preset);
            eng_clean.set_param(5, 0.0); // Noise Residual = 0
            eng_clean.set_param(12, 0.0); // Reverb = 0
            eng_clean.reset();

            let mut eng_res = SympDdspEngine::new(sr, preset);
            eng_res.set_param(12, 0.0); // Reverb = 0
            eng_res.reset();

            let mut cl = [0.0_f32; 64];
            let mut cr = [0.0_f32; 64];
            let mut rl = [0.0_f32; 64];
            let mut rr = [0.0_f32; 64];

            let mut tonal_e = 0.0_f32;
            let mut diff_e = 0.0_f32;
            let note = if preset == DdspPreset::SoloCelloNeural { 48 } else { 64 };
            let note_ev = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note,
                    velocity: 0.85,
                },
            }];

            for blk in 0..240 {
                let e: &[SympEvent] = if blk == 0 { &note_ev } else { &[] };
                eng_clean.process(e, &mut cl, &mut cr);
                eng_res.process(e, &mut rl, &mut rr);
                // Measure steady-state sustain after 160 ms (blk >= 120)
                if blk >= 120 {
                    for i in 0..64 {
                        tonal_e += cl[i] * cl[i];
                        let d = rl[i] - cl[i];
                        diff_e += d * d;
                    }
                }
            }
            let floor_db = 10.0 * (diff_e / tonal_e.max(1e-12)).max(1e-12).log10();
            assert!(
                floor_db <= -35.0,
                "{:?} sustain residual floor too loud: {floor_db:.2} dB (> -35 dB)",
                preset
            );
        }
    }

    #[test]
    fn solo_violin_centroid_hf_hiss_and_rolloff_monotonicity() {
        let sr = 48_000.0_f32;
        let measure_centroid_and_hf = |rolloff_val: f32| -> (f32, f32) {
            let mut eng = SympDdspEngine::new(sr, DdspPreset::SoloViolinNeural);
            eng.set_param(2, rolloff_val);
            eng.reset();
            let ev = [SympEvent {
                sample_offset: 0,
                kind: SympEventKind::NoteOn {
                    note: 69, // A4 = 440 Hz
                    velocity: 0.85,
                },
            }];
            let mut l = [0.0_f32; 64];
            let mut r = [0.0_f32; 64];
            let mut sustain = std::vec::Vec::with_capacity(2048);
            for blk in 0..240 {
                let e: &[SympEvent] = if blk == 0 { &ev } else { &[] };
                eng.process(e, &mut l, &mut r);
                if blk >= 160 && sustain.len() < 2048 {
                    sustain.extend_from_slice(&l);
                }
            }
            // Hann-windowed DFT power spectrum on 2048 samples
            let n = sustain.len();
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            let mut hf_e = 0.0_f64;
            let mut total_e = 0.0_f64;
            for k in 1..(n / 2) {
                let freq = (k as f64) * (sr as f64) / (n as f64);
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                let w_step = core::f64::consts::TAU * (k as f64) / (n as f64);
                for (i, &s) in sustain.iter().enumerate() {
                    let win = 0.5 * (1.0 - (core::f64::consts::TAU * (i as f64) / (n as f64)).cos());
                    let v = (s as f64) * win;
                    let ang = w_step * (i as f64);
                    re += v * ang.cos();
                    im -= v * ang.sin();
                }
                let mag2 = re * re + im * im;
                let mag = mag2.sqrt();
                num += freq * mag;
                den += mag;
                total_e += mag2;
                if freq > 6000.0 {
                    hf_e += mag2;
                }
            }
            let centroid = (num / den.max(1e-12)) as f32;
            let hf_db = (10.0 * (hf_e / total_e.max(1e-12)).max(1e-12).log10()) as f32;
            (centroid, hf_db)
        };

        let (c_bright, _) = measure_centroid_and_hf(0.0);
        let (c_def, hf_def) = measure_centroid_and_hf(0.36);
        let (c_dark, _) = measure_centroid_and_hf(1.0);
        assert!(
            c_bright > c_def && c_def > c_dark,
            "Harmonic Rolloff not monotonic: c_bright={c_bright}, c_def={c_def}, c_dark={c_dark}"
        );
        assert!(
            hf_def <= -34.0,
            "SoloViolinNeural A4 HF Hiss (>6 kHz) too high: {hf_def:.2} dB"
        );
        assert!(
            c_def >= 1500.0 && c_def <= 3200.0,
            "SoloViolinNeural A4 centroid out of realistic range: {c_def:.1} Hz"
        );
    }
}
