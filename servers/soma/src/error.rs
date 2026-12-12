// SPDX-License-Identifier: GPL-3.0-only
//! Error types for the native SexOS SOMA daemon (`servers/soma`).

use alloc::string::String;
use core::fmt;

/// Unified error returned across [`crate::SomaDaemon`] subsystems.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SomaDaemonError {
    /// Invalid PKU key or unaligned SASOS region descriptor.
    PkuViolation(String),
    /// Attempted write or mutation on a read-only sealed base weight / `.craft` region.
    ReadOnlyBaseWeights(String),
    /// Verifier staging compartment policy violation (`NO_NET`, `NO_IDENTITY_WRITE`, `RO_BASE_WEIGHTS`).
    CompartmentPolicyViolation(String),
    /// Missing, malformed, non-passing, or mismatched `soma.receipt/0.1`.
    InvalidReceipt(String),
    /// Candidate `.craft` conflicts with an already-mounted `exclusive_group` or invalid base hash.
    CraftConflict(String),
    /// No staged candidate exists or requested epoch/craft was not found.
    NotFound(String),
    /// Atomic epoch flip exceeded latency budget or rollback history is empty.
    EpochTransitionFailed(String),
    /// Malformed or unsupported `SXP9` IPC frame.
    Sxp9ProtocolError(String),
    /// Malformed, unauthenticated, replayed, or unauthorized `X9MS` v1 cluster frame.
    ClusterSyncError(String),
    /// Malformed or mismatched `hash://blake3:` digest.
    InvalidHashUri(String),
    /// Nightly Fnords/EGM loop cannot run due to battery/unplugged, user activity, or thermal limit.
    ThermalOrActivityDenied(String),
}

impl fmt::Display for SomaDaemonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PkuViolation(msg) => write!(f, "pku violation: {msg}"),
            Self::ReadOnlyBaseWeights(msg) => write!(f, "ro base weights violation: {msg}"),
            Self::CompartmentPolicyViolation(msg) => {
                write!(f, "staging compartment policy violation: {msg}")
            }
            Self::InvalidReceipt(msg) => write!(f, "invalid soma.receipt/0.1: {msg}"),
            Self::CraftConflict(msg) => write!(f, "craft conflict: {msg}"),
            Self::NotFound(msg) => write!(f, "not found: {msg}"),
            Self::EpochTransitionFailed(msg) => write!(f, "epoch transition failed: {msg}"),
            Self::Sxp9ProtocolError(msg) => write!(f, "sxp9 protocol error: {msg}"),
            Self::ClusterSyncError(msg) => write!(f, "x9ms cluster sync error: {msg}"),
            Self::InvalidHashUri(msg) => write!(f, "invalid hash uri: {msg}"),
            Self::ThermalOrActivityDenied(msg) => write!(f, "thermal/activity denied: {msg}"),
        }
    }
}
