// SPDX-License-Identifier: Apache-2.0
//! `#![no_std]` Energy-Guided Manifold (`EgmPort`) interface and 4D `RelativityCoords`.
//!
//! Defines the hardware-agnostic, deterministic trait boundary connecting
//! multimodal perception and structural constraints (`Text`, `CodeAst`, `VisionVla`,
//! `HardwareMmio`, `AudioSensor`) into a shared continuous relaxation manifold.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::blake3::{format_blake3, Blake3Hasher};

/// Modality identifier for coordinates and [`EgmPort`] implementations.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModalityId {
    Text = 0,
    CodeAst = 1,
    VisionVla = 2,
    HardwareMmio = 3,
    AudioSensor = 4,
}

/// Unified 4D coordinate tuple anchored across modalities.
///
/// Spatial/source offsets are measured relative to sibling nodes via
/// [`RelativityCoords::relative_delta`], making relational energy terms invariant
/// under global translation or source-file line/column shifts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RelativityCoords {
    pub modality_id: ModalityId,
    pub spatial_x_or_col: i32,
    pub spatial_y_or_line: i32,
    pub causal_hop: i32,
}

impl RelativityCoords {
    /// Construct a 4D coordinate tuple.
    pub const fn new(
        modality_id: ModalityId,
        spatial_x_or_col: i32,
        spatial_y_or_line: i32,
        causal_hop: i32,
    ) -> Self {
        Self {
            modality_id,
            spatial_x_or_col,
            spatial_y_or_line,
            causal_hop,
        }
    }

    /// Return `(dx, dy, dhop)` from `self` to `other`.
    ///
    /// Strictly invariant under global `(spatial_x_or_col, spatial_y_or_line)`
    /// and `causal_hop` shifts applied equally to both coordinates.
    pub const fn relative_delta(&self, other: &Self) -> (i32, i32, i32) {
        (
            other.spatial_x_or_col.wrapping_sub(self.spatial_x_or_col),
            other.spatial_y_or_line.wrapping_sub(self.spatial_y_or_line),
            other.causal_hop.wrapping_sub(self.causal_hop),
        )
    }

    /// Normalize the 4D coordinate tuple into deterministic bounded `f32` values.
    ///
    /// `modality_id` maps into `[0.0, 1.0]`, and the three signed integer axes
    /// map smoothly and monotonically into `[-1.0, 1.0]` via `v / (1 + |v|)`
    /// (extreme `i32::MIN`/`i32::MAX` round to `±1.0_f32` in IEEE-754 single precision).
    pub fn to_normalized_f32(&self) -> [f32; 4] {
        [
            (self.modality_id as u8 as f32) / 4.0,
            normalize_i32(self.spatial_x_or_col),
            normalize_i32(self.spatial_y_or_line),
            normalize_i32(self.causal_hop),
        ]
    }
}

#[inline]
fn normalize_i32(v: i32) -> f32 {
    let vf = v as f64;
    let abs_vf = if vf < 0.0 { -vf } else { vf };
    (vf / (1.0 + abs_vf)) as f32
}

/// Errors produced by [`EgmTensor`] construction and [`EgmPort`] evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EgmError {
    ShapeMismatch { expected: usize, got: usize },
    InvalidState(&'static str),
    HardConstraintViolation(String),
}

impl fmt::Display for EgmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch { expected, got } => {
                write!(
                    f,
                    "EGM tensor shape mismatch: expected {expected} elements, got {got}"
                )
            }
            Self::InvalidState(reason) => write!(f, "invalid EGM state: {reason}"),
            Self::HardConstraintViolation(detail) => {
                write!(f, "EGM hard constraint violation: {detail}")
            }
        }
    }
}

impl core::error::Error for EgmError {}

/// Row-major `f32` state or gradient tensor on the Energy-Guided Manifold.
#[derive(Debug, Clone, PartialEq)]
pub struct EgmTensor {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl EgmTensor {
    /// Allocate a zero-initialized `rows x cols` tensor, returning an error if
    /// `rows * cols` overflows `usize` or allocation fails. Prefer this over
    /// [`EgmTensor::zeros`] for untrusted dimensions.
    pub fn try_zeros(rows: usize, cols: usize) -> Result<Self, EgmError> {
        let len = rows
            .checked_mul(cols)
            .ok_or(EgmError::InvalidState("tensor dimensions overflow usize"))?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| EgmError::InvalidState("tensor allocation failed"))?;
        data.resize(len, 0.0);
        Ok(Self { rows, cols, data })
    }

    /// Allocate a zero-initialized `rows x cols` tensor.
    ///
    /// Returns an empty `0 x 0` tensor if `rows * cols` overflows `usize` or
    /// allocation fails. Prefer [`EgmTensor::try_zeros`] to handle errors
    /// explicitly when dimensions come from untrusted input.
    #[deprecated(note = "use try_zeros to avoid conflating overflow/OOM with 0x0")]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        match Self::try_zeros(rows, cols) {
            Ok(tensor) => tensor,
            Err(_) => Self {
                rows: 0,
                cols: 0,
                data: Vec::new(),
            },
        }
    }

    /// Construct a tensor from an existing flat buffer, verifying `data.len() == rows * cols`.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, EgmError> {
        let expected = rows
            .checked_mul(cols)
            .ok_or(EgmError::InvalidState("tensor dimensions overflow usize"))?;
        if data.len() != expected {
            return Err(EgmError::ShapeMismatch {
                expected,
                got: data.len(),
            });
        }
        Ok(Self { rows, cols, data })
    }

    /// Total number of scalar elements (`rows * cols`).
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` when the tensor contains zero elements.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Deterministic Euclidean L2 norm computed without `std`.
    pub fn l2_norm(&self) -> f32 {
        let mut sum_sq = 0.0_f64;
        for &v in &self.data {
            let vf = v as f64;
            sum_sq += vf * vf;
        }
        if sum_sq == 0.0 {
            return 0.0;
        }
        if !sum_sq.is_finite() {
            return if sum_sq.is_nan() {
                f32::NAN
            } else {
                f32::INFINITY
            };
        }
        sqrt_f64(sum_sq) as f32
    }

    /// Zero all elements in-place while preserving `(rows, cols)` shape.
    pub fn clear(&mut self) {
        self.data.fill(0.0);
    }

    /// Deterministic `blake3:<64-hex>` digest over shape `(rows, cols)` and raw `f32` LE bytes.
    ///
    /// Streams directly into [`Blake3Hasher`] with zero intermediate buffer allocation.
    pub fn blake3_hash(&self) -> String {
        let mut hasher = Blake3Hasher::new();
        hasher.update(&(self.rows as u64).to_le_bytes());
        hasher.update(&(self.cols as u64).to_le_bytes());
        for &val in &self.data {
            hasher.update(&val.to_le_bytes());
        }
        format_blake3(&hasher.finalize())
    }
}

/// Deterministic `#![no_std]` square root for positive finite `f64` values.
#[inline]
fn sqrt_f64(x: f64) -> f64 {
    // Scale up subnormals by 2^54 and rescale output by 2^-27 to keep bit-guess valid.
    let (scaled, rescale) = if x < f64::MIN_POSITIVE {
        (x * 18_014_398_509_481_984.0_f64, 1.0_f64 / 134_217_728.0_f64)
    } else {
        (x, 1.0_f64)
    };
    let mut s = f64::from_bits((scaled.to_bits() >> 1) + (0x3ff0_0000_0000_0000_u64 >> 1));
    for _ in 0..7 {
        s = 0.5 * (s + scaled / s);
    }
    s * rescale
}

/// Multimodal port coupling domain energy and hard constraints into the shared EGM state.
pub trait EgmPort: Send + Sync {
    /// Human-readable port identifier.
    fn port_name(&self) -> &str;

    /// Modality served by this port.
    fn modality(&self) -> ModalityId;

    /// Dynamic precision / surprise weighting gain `w_i`.
    fn precision_weight(&self) -> f32 {
        1.0
    }

    /// Compute scalar energy `E_i` and accumulate its gradient into `grad_out`.
    fn compute_energy_grad(
        &self,
        egm_state: &EgmTensor,
        coords: &[RelativityCoords],
        grad_out: &mut EgmTensor,
    ) -> Result<f32, EgmError>;

    /// Infinite-energy `E_hard = inf` hard projection applied after each relaxation step.
    fn hard_project(&self, _egm_state: &mut EgmTensor) -> Result<(), EgmError> {
        Ok(())
    }
}
