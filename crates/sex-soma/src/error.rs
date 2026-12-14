// SPDX-License-Identifier: Apache-2.0
//! Error types for the `sex-soma` engine and `soma-contract` v0.1 validator.

use alloc::string::String;
use core::fmt;

/// All errors returned by `sex-soma` parsing, hashing, cryptographic
/// verification, schema validation, and PKU epoch arena transitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SomaError {
    /// Non-finite IEEE-754 floating point value (`NaN` or `Infinity`), forbidden by RFC 8785.
    NonFiniteFloat,
    /// Invalid UTF-8 or malformed JSON/TOML input.
    ParseError(String),
    /// Native TOML datetime literal encountered; `soma-contract` v0.1 requires RFC 3339 strings.
    NativeTomlDatetimeNotAllowed(String),
    /// Missing or malformed `schema` field.
    MalformedSchemaField(String),
    /// Unrecognized document kind in `schema` (`soma.<kind>/<ver>`).
    UnknownDocumentKind(String),
    /// Unsupported `schema` version (this reader only speaks `0.1`).
    UnsupportedSchemaVersion { expected: &'static str, found: String },
    /// Document kind mismatch against caller expectation.
    UnexpectedDocumentKind { expected: &'static str, found: String },
    /// Unknown top-level or object key outside `[ext]` (or non-`additionalProperties` map).
    UnknownKey { path: String, key: String },
    /// Required field missing from a schema object.
    MissingRequiredField { path: String, field: &'static str },
    /// Field has wrong type or fails schema constraint/pattern.
    InvalidField { path: String, detail: String },
    /// Duplicate file path in a craft manifest.
    DuplicateFilePath(String),
    /// Unsafe executable or pickle-capable format rejected by Rule 2 (data-only).
    UnsafeCraftFormat(String),
    /// Missing or undeclared or mismatched file in craft directory/payload.
    CraftVerificationFailed(String),
    /// Invalid `blake3:<64-hex>` digest string.
    InvalidBlake3Hash(String),
    /// Invalid Ed25519 public key, signature encoding, or cryptographic signature failure.
    SignatureError(String),
    /// Receipt gate policy is inconsistent with its own metrics or failed.
    ReceiptGateError(String),
    /// PKU key out of range (`1..=15`) or access violation (`WD=1` write attempted).
    PkuError(String),
    /// Alignment or capacity constraint violated on 2 MiB huge-page / unified memory region.
    ArenaLayoutError(String),
    /// Base hash pinning mismatch (`craft.base.hash != epoch.spine.hash`) or group conflict.
    MountRejected(String),
    /// Staging verifier gate rejected epoch promotion (Rule 6: no valid receipt).
    StagingGateRejected(String),
    /// Rollback requested for an unknown or invalid epoch.
    RollbackError(String),
}

impl fmt::Display for SomaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteFloat => write!(f, "NaN and Infinity are not allowed in RFC 8785 JSON"),
            Self::ParseError(msg) => write!(f, "parse error: {msg}"),
            Self::NativeTomlDatetimeNotAllowed(k) => {
                write!(f, "native TOML datetime not allowed at {k}; use RFC 3339 string")
            }
            Self::MalformedSchemaField(s) => write!(f, "missing or malformed schema field: {s}"),
            Self::UnknownDocumentKind(k) => write!(f, "unknown document kind: {k}"),
            Self::UnsupportedSchemaVersion { expected, found } => write!(
                f,
                "unsupported contract version {found} (this reader speaks {expected})"
            ),
            Self::UnexpectedDocumentKind { expected, found } => {
                write!(f, "expected {expected} document, got {found}")
            }
            Self::UnknownKey { path, key } => write!(f, "unknown key '{key}' at {path}"),
            Self::MissingRequiredField { path, field } => {
                write!(f, "missing required field '{field}' at {path}")
            }
            Self::InvalidField { path, detail } => write!(f, "invalid field at {path}: {detail}"),
            Self::DuplicateFilePath(p) => write!(f, "duplicate file path: {p}"),
            Self::UnsafeCraftFormat(p) => {
                write!(f, "unsafe executable or pickle-capable format rejected: {p}")
            }
            Self::CraftVerificationFailed(msg) => write!(f, "craft verification failed: {msg}"),
            Self::InvalidBlake3Hash(s) => write!(f, "invalid blake3 hash: {s}"),
            Self::SignatureError(msg) => write!(f, "signature error: {msg}"),
            Self::ReceiptGateError(msg) => write!(f, "receipt gate error: {msg}"),
            Self::PkuError(msg) => write!(f, "PKU protection error: {msg}"),
            Self::ArenaLayoutError(msg) => write!(f, "arena layout error: {msg}"),
            Self::MountRejected(msg) => write!(f, "mount rejected: {msg}"),
            Self::StagingGateRejected(msg) => write!(f, "staging gate rejected: {msg}"),
            Self::RollbackError(msg) => write!(f, "rollback error: {msg}"),
        }
    }
}
