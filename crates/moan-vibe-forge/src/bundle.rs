// SPDX-License-Identifier: GPL-3.0-only
//! Portable `.moanforge` JSON bundle serialization, FNV-1a 64-bit integrity
//! checksum, and strict adversarial validation on load.

use serde::{Deserialize, Serialize};
use std::fmt;

use crate::opcodes::{
    validate_program, ForgeKind, ForgeOp, ForgeParamSpec, ForgePreset, ForgeProgram,
    ValidationError, DEFAULT_FUEL_LIMIT, NUM_PARAMS,
};

/// Maximum permitted `.moanforge` bundle size (1 MiB).
pub const MAX_BUNDLE_BYTES: usize = 1_048_576;
/// Current `.moanforge` bundle schema version.
pub const MOANFORGE_FORMAT_VERSION: u32 = 1;

const FNV1A_64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0100_0000_01b3;

#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = FNV1A_64_OFFSET;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV1A_64_PRIME);
    }
    hash
}

fn default_fuel() -> u32 {
    DEFAULT_FUEL_LIMIT
}

/// Errors returned when validating, serializing, or loading a `.moanforge` bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BundleError {
    TooLarge { len: usize, max: usize },
    UnsupportedVersion(u32),
    InvalidJson(String),
    ChecksumMismatch { expected: u64, actual: u64 },
    Validation(ValidationError),
}

impl fmt::Display for BundleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge { len, max } => {
                write!(f, "bundle size {len} bytes exceeds limit {max} bytes")
            }
            Self::UnsupportedVersion(v) => write!(f, "unsupported .moanforge version {v}"),
            Self::InvalidJson(msg) => write!(f, "invalid .moanforge JSON: {msg}"),
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                "checksum mismatch (expected 0x{expected:016x}, got 0x{actual:016x})"
            ),
            Self::Validation(err) => write!(f, "bytecode validation failed: {err:?}"),
        }
    }
}

impl std::error::Error for BundleError {}

impl From<ValidationError> for BundleError {
    fn from(value: ValidationError) -> Self {
        Self::Validation(value)
    }
}

/// Portable `.moanforge` bundle file representation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MoanForgeBundle {
    pub format_version: u32,
    pub id: String,
    pub name: String,
    pub kind: ForgeKind,
    pub author_prompt: String,
    pub params: Vec<ForgeParamSpec>,
    pub bytecode: Vec<ForgeOp>,
    pub presets: Vec<ForgePreset>,
    #[serde(default = "default_fuel")]
    pub fuel_limit: u32,
    pub checksum_fnv64: u64,
}

impl MoanForgeBundle {
    /// Builds a validated `.moanforge` bundle with computed FNV-1a 64-bit checksum.
    pub fn from_program(
        program: &ForgeProgram,
        author_prompt: impl Into<String>,
        presets: Vec<ForgePreset>,
    ) -> Result<Self, BundleError> {
        validate_program(program)?;
        let mut bundle = Self {
            format_version: MOANFORGE_FORMAT_VERSION,
            id: program.id.clone(),
            name: program.name.clone(),
            kind: program.kind,
            author_prompt: author_prompt.into(),
            params: program.param_meta.clone(),
            bytecode: program.ops.clone(),
            presets,
            fuel_limit: program.fuel_limit,
            checksum_fnv64: 0,
        };
        bundle.checksum_fnv64 = bundle.compute_checksum()?;
        Ok(bundle)
    }

    /// Computes canonical FNV-1a 64-bit checksum over all payload fields (with `checksum_fnv64 = 0`).
    pub fn compute_checksum(&self) -> Result<u64, BundleError> {
        let mut canonical = self.clone();
        canonical.checksum_fnv64 = 0;
        let encoded =
            serde_json::to_vec(&canonical).map_err(|e| BundleError::InvalidJson(e.to_string()))?;
        Ok(fnv1a_64(&encoded))
    }

    /// Converts this bundle into a validated [`ForgeProgram`].
    pub fn to_program(&self) -> Result<ForgeProgram, BundleError> {
        let program = ForgeProgram {
            id: self.id.clone(),
            name: self.name.clone(),
            kind: self.kind,
            param_meta: self.params.clone(),
            ops: self.bytecode.clone(),
            fuel_limit: self.fuel_limit,
        };
        validate_program(&program)?;
        Ok(program)
    }

    /// Serializes this bundle to JSON bytes, verifying size `<= MAX_BUNDLE_BYTES`.
    pub fn to_json_bytes(&self) -> Result<Vec<u8>, BundleError> {
        let _ = self.to_program()?;
        let mut copy = self.clone();
        copy.checksum_fnv64 = copy.compute_checksum()?;
        let bytes =
            serde_json::to_vec_pretty(&copy).map_err(|e| BundleError::InvalidJson(e.to_string()))?;
        if bytes.len() > MAX_BUNDLE_BYTES {
            return Err(BundleError::TooLarge {
                len: bytes.len(),
                max: MAX_BUNDLE_BYTES,
            });
        }
        Ok(bytes)
    }

    /// Validates size, format version, checksum, parameter bounds, and bytecode from JSON bytes.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, BundleError> {
        if bytes.len() > MAX_BUNDLE_BYTES {
            return Err(BundleError::TooLarge {
                len: bytes.len(),
                max: MAX_BUNDLE_BYTES,
            });
        }
        let bundle: Self =
            serde_json::from_slice(bytes).map_err(|e| BundleError::InvalidJson(e.to_string()))?;
        if bundle.format_version != MOANFORGE_FORMAT_VERSION {
            return Err(BundleError::UnsupportedVersion(bundle.format_version));
        }
        if bundle.params.len() > NUM_PARAMS {
            return Err(BundleError::Validation(ValidationError::TooManyParams {
                len: bundle.params.len(),
                max: NUM_PARAMS,
            }));
        }
        let expected = bundle.compute_checksum()?;
        if bundle.checksum_fnv64 != expected {
            return Err(BundleError::ChecksumMismatch {
                expected,
                actual: bundle.checksum_fnv64,
            });
        }
        let _ = bundle.to_program()?;
        Ok(bundle)
    }
}
