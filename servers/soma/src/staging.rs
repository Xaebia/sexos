// SPDX-License-Identifier: GPL-3.0-only
//! Hardware-isolated Verifier Staging Compartment for `.craft` candidates.
//!
//! Enforces three non-negotiable compartment invariants before and during verification:
//! - `NO_NET`: network egress/ingress capability bits are cleared (`sandbox.network == false`).
//! - `NO_IDENTITY_WRITE`: identity/vault mutation capability bits are cleared.
//! - `RO_BASE_WEIGHTS`: base model PKU key is locked `AD=0, WD=1` (`pkru_is_read_only == true`).
//!
//! No staged `.craft` candidate may flip the active epoch without a valid,
//! self-consistent, passing `soma.receipt/0.1` bound to both the candidate
//! `hash://blake3:` digest and the active base model hash.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::crypto::{
    blake3_hash, format_blake3, format_hash_uri, hash_uris_equal, parse_hash_uri,
};
use crate::error::SomaDaemonError;
use crate::pku::{
    pkru_allows_write, pkru_is_read_only, reader_pkru_mask, BaseModelSlot, CraftSlot, HostProfile,
    UnifiedMemoryRegionDesc,
};

/// Frozen SOMA receipt schema identifier.
pub const SCHEMA_RECEIPT_V01: &str = "soma.receipt/0.1";

/// Capability bit: network access (MUST be 0 in staging compartment).
pub const CAP_NET: u32 = 1 << 0;
/// Capability bit: identity/vault write access (MUST be 0 in staging compartment).
pub const CAP_IDENTITY_WRITE: u32 = 1 << 1;
/// Capability bit: write access to base model weights (MUST be 0 in staging compartment).
pub const CAP_BASE_WEIGHTS_WRITE: u32 = 1 << 2;
/// Capability bit: read-only access to base model weights.
pub const CAP_BASE_WEIGHTS_READ: u32 = 1 << 3;
/// Capability bit: read-write access to isolated staging scratchpad only.
pub const CAP_STAGING_SCRATCH_RW: u32 = 1 << 4;

/// Required safe capability mask for staging verifiers (`NO_NET | NO_IDENTITY_WRITE | RO_BASE_WEIGHTS`).
pub const ISOLATED_STAGING_CAPS: u32 = CAP_BASE_WEIGHTS_READ | CAP_STAGING_SCRATCH_RW;

/// Attestation strength of a `soma.receipt/0.1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AttestationLevel {
    SelfClaim = 0,
    PeerVerified = 1,
    HardwareAttested = 2,
}

impl AttestationLevel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SelfClaim => "self",
            Self::PeerVerified => "peer",
            Self::HardwareAttested => "hardware",
        }
    }

    pub fn from_str(s: &str) -> Result<Self, SomaDaemonError> {
        match s {
            "self" => Ok(Self::SelfClaim),
            "peer" => Ok(Self::PeerVerified),
            "hardware" => Ok(Self::HardwareAttested),
            _ => Err(SomaDaemonError::InvalidReceipt(format!(
                "unknown attestation level '{s}'"
            ))),
        }
    }
}

/// Hardware-enforced sandbox state of a staged verifier execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompartmentSandbox {
    pub caps_mask: u32,
    pub base_pku_key: u8,
    pub base_pkru: u32,
    pub craft_pku_key: u8,
    pub craft_pkru: u32,
    pub no_net: bool,
    pub no_identity_write: bool,
    pub ro_base_weights: bool,
}

impl CompartmentSandbox {
    /// Builds a compliant isolated staging sandbox for `base_pku_key` and `craft_pku_key`.
    pub fn isolated(base_pku_key: u8, craft_pku_key: u8) -> Result<Self, SomaDaemonError> {
        if base_pku_key == craft_pku_key {
            return Err(SomaDaemonError::CompartmentPolicyViolation(String::from(
                "staged craft must not reuse base model PKU key",
            )));
        }
        let base_pkru = reader_pkru_mask(base_pku_key)?;
        let craft_pkru = reader_pkru_mask(craft_pku_key)?;
        let sb = Self {
            caps_mask: ISOLATED_STAGING_CAPS,
            base_pku_key,
            base_pkru,
            craft_pku_key,
            craft_pkru,
            no_net: true,
            no_identity_write: true,
            ro_base_weights: true,
        };
        sb.verify_invariants()?;
        Ok(sb)
    }

    /// Strictly checks `NO_NET`, `NO_IDENTITY_WRITE`, and `RO_BASE_WEIGHTS` hardware invariants.
    pub fn verify_invariants(&self) -> Result<(), SomaDaemonError> {
        if !self.no_net || (self.caps_mask & CAP_NET) != 0 {
            return Err(SomaDaemonError::CompartmentPolicyViolation(String::from(
                "NO_NET violated in verifier staging compartment",
            )));
        }
        if !self.no_identity_write || (self.caps_mask & CAP_IDENTITY_WRITE) != 0 {
            return Err(SomaDaemonError::CompartmentPolicyViolation(String::from(
                "NO_IDENTITY_WRITE violated in verifier staging compartment",
            )));
        }
        if !self.ro_base_weights
            || (self.caps_mask & CAP_BASE_WEIGHTS_WRITE) != 0
            || !pkru_is_read_only(self.base_pkru, self.base_pku_key)
            || pkru_allows_write(self.base_pkru, self.base_pku_key)
        {
            return Err(SomaDaemonError::CompartmentPolicyViolation(String::from(
                "RO_BASE_WEIGHTS violated: base PKU key is not sealed WD=1, AD=0",
            )));
        }
        Ok(())
    }
}

/// Policy enforced by [`StagingCompartment`] when staging and promoting `.craft` deltas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompartmentPolicy {
    pub min_attestation: AttestationLevel,
    pub default_min_delta: f64,
    pub default_max_regression: f64,
    pub max_flip_ns: u64,
}

impl Default for CompartmentPolicy {
    fn default() -> Self {
        Self {
            min_attestation: AttestationLevel::SelfClaim,
            default_min_delta: 0.02,
            default_max_regression: 0.01,
            max_flip_ns: 10_000,
        }
    }
}

/// Validated `soma.receipt/0.1` proof required for promoting a `.craft` epoch.
#[derive(Clone, Debug, PartialEq)]
pub struct SomaReceipt {
    pub schema: String,
    pub subject_name: String,
    pub subject_version: String,
    pub subject_hash: String,
    pub base_model_id: String,
    pub base_hash: String,
    pub suite_id: String,
    pub suite_version: String,
    pub attestation_level: AttestationLevel,
    pub verifier_id: String,
    pub sandbox_network: bool,
    pub sandbox_identity_write: bool,
    pub sandbox_ro_base_weights: bool,
    pub primary_metric: String,
    pub baseline_metrics: BTreeMap<String, f64>,
    pub candidate_metrics: BTreeMap<String, f64>,
    pub min_delta: f64,
    pub max_regression: f64,
    pub gate_passed: bool,
    pub issued_at: String,
}

impl SomaReceipt {
    /// Computes deterministic content hash URI (`hash://blake3:...`) of this receipt's canonical JSON.
    pub fn content_hash_uri(&self) -> String {
        let json = self.to_canonical_json();
        format_hash_uri(&blake3_hash(json.as_bytes()))
    }

    /// Evaluates metric gate rules (`candidate[primary] - baseline[primary] >= min_delta`
    /// and no secondary metric regresses by more than `max_regression`).
    pub fn evaluate_metrics_gate(&self) -> Result<(), SomaDaemonError> {
        if self.primary_metric.is_empty() {
            return Err(SomaDaemonError::InvalidReceipt(String::from(
                "primary_metric must be non-empty",
            )));
        }
        if !self.min_delta.is_finite() || !self.max_regression.is_finite() || self.max_regression < 0.0 {
            return Err(SomaDaemonError::InvalidReceipt(String::from(
                "invalid gate threshold values",
            )));
        }
        let base_primary = self
            .baseline_metrics
            .get(&self.primary_metric)
            .copied()
            .ok_or_else(|| {
                SomaDaemonError::InvalidReceipt(format!(
                    "baseline missing primary metric '{}'",
                    self.primary_metric
                ))
            })?;
        let cand_primary = self
            .candidate_metrics
            .get(&self.primary_metric)
            .copied()
            .ok_or_else(|| {
                SomaDaemonError::InvalidReceipt(format!(
                    "candidate missing primary metric '{}'",
                    self.primary_metric
                ))
            })?;
        if !base_primary.is_finite() || !cand_primary.is_finite() {
            return Err(SomaDaemonError::InvalidReceipt(String::from(
                "non-finite primary metric score",
            )));
        }
        let delta = cand_primary - base_primary;
        if delta + 1e-12 < self.min_delta {
            return Err(SomaDaemonError::InvalidReceipt(format!(
                "primary metric '{}' delta {delta:.6} below min_delta {:.6}",
                self.primary_metric, self.min_delta
            )));
        }
        for (metric, &base_val) in &self.baseline_metrics {
            if let Some(&cand_val) = self.candidate_metrics.get(metric) {
                if !base_val.is_finite() || !cand_val.is_finite() {
                    return Err(SomaDaemonError::InvalidReceipt(format!(
                        "non-finite metric '{metric}'"
                    )));
                }
                let regression = base_val - cand_val;
                if regression - 1e-12 > self.max_regression {
                    return Err(SomaDaemonError::InvalidReceipt(format!(
                        "metric '{metric}' regressed by {regression:.6} > max_regression {:.6}",
                        self.max_regression
                    )));
                }
            }
        }
        Ok(())
    }

    /// Verifies that this receipt is a valid passing `soma.receipt/0.1` for the staged
    /// candidate `.craft` and active base model under `policy`.
    pub fn verify_for_promotion(
        &self,
        expected_craft_hash: &str,
        expected_base_hash: &str,
        policy: &CompartmentPolicy,
    ) -> Result<(), SomaDaemonError> {
        if self.schema != SCHEMA_RECEIPT_V01 {
            return Err(SomaDaemonError::InvalidReceipt(format!(
                "unsupported schema '{}', expected '{SCHEMA_RECEIPT_V01}'",
                self.schema
            )));
        }
        if !hash_uris_equal(&self.subject_hash, expected_craft_hash) {
            return Err(SomaDaemonError::InvalidReceipt(format!(
                "receipt subject hash '{}' does not match staged craft '{}'",
                self.subject_hash, expected_craft_hash
            )));
        }
        if !hash_uris_equal(&self.base_hash, expected_base_hash) {
            return Err(SomaDaemonError::InvalidReceipt(format!(
                "receipt base hash '{}' does not match active base '{}'",
                self.base_hash, expected_base_hash
            )));
        }
        if self.attestation_level < policy.min_attestation {
            return Err(SomaDaemonError::InvalidReceipt(format!(
                "attestation '{}' below required '{}'",
                self.attestation_level.as_str(),
                policy.min_attestation.as_str()
            )));
        }
        if self.sandbox_network {
            return Err(SomaDaemonError::CompartmentPolicyViolation(String::from(
                "receipt sandbox had network=true (NO_NET required)",
            )));
        }
        if self.sandbox_identity_write {
            return Err(SomaDaemonError::CompartmentPolicyViolation(String::from(
                "receipt sandbox had identity_write=true (NO_IDENTITY_WRITE required)",
            )));
        }
        if !self.sandbox_ro_base_weights {
            return Err(SomaDaemonError::CompartmentPolicyViolation(String::from(
                "receipt sandbox had ro_base_weights=false (RO_BASE_WEIGHTS required)",
            )));
        }
        if !self.gate_passed {
            return Err(SomaDaemonError::InvalidReceipt(String::from(
                "receipt gate.passed is false",
            )));
        }
        self.evaluate_metrics_gate()?;
        Ok(())
    }

    /// Serializes this receipt into deterministic JSON compatible with `soma.receipt/0.1`.
    pub fn to_canonical_json(&self) -> String {
        let mut base_entries = Vec::with_capacity(self.baseline_metrics.len());
        for (k, v) in &self.baseline_metrics {
            base_entries.push(format!("\"{}\":{v}", escape_json(k)));
        }
        let mut cand_entries = Vec::with_capacity(self.candidate_metrics.len());
        for (k, v) in &self.candidate_metrics {
            cand_entries.push(format!("\"{}\":{v}", escape_json(k)));
        }
        let subj_short = parse_hash_uri(&self.subject_hash)
            .map(|d| format_blake3(&d))
            .unwrap_or_else(|_| self.subject_hash.clone());
        let base_short = parse_hash_uri(&self.base_hash)
            .map(|d| format_blake3(&d))
            .unwrap_or_else(|_| self.base_hash.clone());
        format!(
            "{{\"attestation\":{{\"level\":\"{}\",\"sandbox\":{{\"identity_write\":{},\"network\":{},\"ro_base_weights\":{}}},\"verifier_id\":\"{}\"}},\"base\":{{\"hash\":\"{}\",\"model_id\":\"{}\"}},\"gate\":{{\"passed\":{},\"policy\":{{\"max_regression\":{},\"min_delta\":{}}}}},\"issued_at\":\"{}\",\"results\":{{\"baseline\":{{{}}},\"candidate\":{{{}}},\"primary_metric\":\"{}\"}},\"schema\":\"{}\",\"subject\":{{\"hash\":\"{}\",\"kind\":\"craft\",\"name\":\"{}\",\"version\":\"{}\"}},\"suite\":{{\"id\":\"{}\",\"version\":\"{}\"}}}}",
            self.attestation_level.as_str(),
            self.sandbox_identity_write,
            self.sandbox_network,
            self.sandbox_ro_base_weights,
            escape_json(&self.verifier_id),
            escape_json(&base_short),
            escape_json(&self.base_model_id),
            self.gate_passed,
            self.max_regression,
            self.min_delta,
            escape_json(&self.issued_at),
            base_entries.join(","),
            cand_entries.join(","),
            escape_json(&self.primary_metric),
            escape_json(&self.schema),
            escape_json(&subj_short),
            escape_json(&self.subject_name),
            escape_json(&self.subject_version),
            escape_json(&self.suite_id),
            escape_json(&self.suite_version),
        )
    }

    /// Parses a compact JSON `soma.receipt/0.1` payload (wire or file format).
    pub fn from_json(input: &str) -> Result<Self, SomaDaemonError> {
        let schema = extract_json_str(input, "\"schema\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing schema")))?;
        if schema != SCHEMA_RECEIPT_V01 {
            return Err(SomaDaemonError::InvalidReceipt(format!(
                "unsupported schema '{schema}'"
            )));
        }

        let subj_block = extract_json_object(input, "\"subject\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing subject")))?;
        let subject_name = extract_json_str(subj_block, "\"name\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing subject.name")))?;
        let subject_version = extract_json_str(subj_block, "\"version\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing subject.version")))?;
        let subject_hash = extract_json_str(subj_block, "\"hash\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing subject.hash")))?;
        let _ = parse_hash_uri(&subject_hash)?;

        let base_block = extract_json_object(input, "\"base\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing base")))?;
        let base_model_id = extract_json_str(base_block, "\"model_id\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing base.model_id")))?;
        let base_hash = extract_json_str(base_block, "\"hash\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing base.hash")))?;
        let _ = parse_hash_uri(&base_hash)?;

        let suite_block = extract_json_object(input, "\"suite\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing suite")))?;
        let suite_id = extract_json_str(suite_block, "\"id\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing suite.id")))?;
        let suite_version = extract_json_str(suite_block, "\"version\"")
            .unwrap_or_else(|| String::from("0.1.0"));

        let att_block = extract_json_object(input, "\"attestation\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing attestation")))?;
        let level_str = extract_json_str(att_block, "\"level\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing attestation.level")))?;
        let attestation_level = AttestationLevel::from_str(&level_str)?;
        let verifier_id = extract_json_str(att_block, "\"verifier_id\"")
            .unwrap_or_else(|| String::from("local-sandbox"));
        let sb_block = extract_json_object(att_block, "\"sandbox\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing attestation.sandbox")))?;
        let sandbox_network = extract_json_bool(sb_block, "\"network\"").unwrap_or(true);
        let sandbox_identity_write = extract_json_bool(sb_block, "\"identity_write\"").unwrap_or(false);
        let sandbox_ro_base_weights = extract_json_bool(sb_block, "\"ro_base_weights\"").unwrap_or(true);

        let res_block = extract_json_object(input, "\"results\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing results")))?;
        let primary_metric = extract_json_str(res_block, "\"primary_metric\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing results.primary_metric")))?;
        let baseline_obj = extract_json_object(res_block, "\"baseline\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing results.baseline")))?;
        let candidate_obj = extract_json_object(res_block, "\"candidate\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing results.candidate")))?;
        let baseline_metrics = parse_metrics_map(baseline_obj)?;
        let candidate_metrics = parse_metrics_map(candidate_obj)?;

        let gate_block = extract_json_object(input, "\"gate\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing gate")))?;
        let gate_passed = extract_json_bool(gate_block, "\"passed\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing gate.passed")))?;
        let policy_block = extract_json_object(gate_block, "\"policy\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing gate.policy")))?;
        let min_delta = extract_json_f64(policy_block, "\"min_delta\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing gate.policy.min_delta")))?;
        let max_regression = extract_json_f64(policy_block, "\"max_regression\"")
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("missing gate.policy.max_regression")))?;
        let issued_at = extract_json_str(input, "\"issued_at\"")
            .unwrap_or_else(|| String::from("1970-01-01T00:00:00Z"));

        Ok(Self {
            schema,
            subject_name,
            subject_version,
            subject_hash,
            base_model_id,
            base_hash,
            suite_id,
            suite_version,
            attestation_level,
            verifier_id,
            sandbox_network,
            sandbox_identity_write,
            sandbox_ro_base_weights,
            primary_metric,
            baseline_metrics,
            candidate_metrics,
            min_delta,
            max_regression,
            gate_passed,
            issued_at,
        })
    }
}

/// Candidate `.craft` adapter residing inside the isolated verifier staging compartment.
#[derive(Clone, Debug, PartialEq)]
pub struct StagedCraft {
    pub craft_id: String,
    pub version: String,
    pub hash_uri: String,
    pub base_hash_uri: String,
    pub exclusive_group: Option<String>,
    pub delta_bytes: Vec<u8>,
    pub staging_region: UnifiedMemoryRegionDesc,
    pub sandbox: CompartmentSandbox,
    pub receipt: Option<SomaReceipt>,
}

/// Hardware-isolated verifier staging compartment owned by [`crate::SomaDaemon`].
pub struct StagingCompartment {
    policy: CompartmentPolicy,
    staged: BTreeMap<String, StagedCraft>,
    verifications_run: u64,
    violations_blocked: u64,
}

impl StagingCompartment {
    /// Creates an empty [`StagingCompartment`] with `policy`.
    pub fn new(policy: CompartmentPolicy) -> Self {
        Self {
            policy,
            staged: BTreeMap::new(),
            verifications_run: 0,
            violations_blocked: 0,
        }
    }

    pub fn policy(&self) -> &CompartmentPolicy {
        &self.policy
    }

    pub fn staged_count(&self) -> usize {
        self.staged.len()
    }

    pub fn get(&self, craft_id: &str) -> Option<&StagedCraft> {
        self.staged.get(craft_id)
    }

    pub fn verifications_run(&self) -> u64 {
        self.verifications_run
    }

    pub fn violations_blocked(&self) -> u64 {
        self.violations_blocked
    }

    /// Stages a candidate `.craft` delta into the hardware-isolated staging compartment.
    ///
    /// Rejects any attempt to request network access, identity writes, or writable base weights.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_candidate(
        &mut self,
        base_model: &BaseModelSlot,
        craft_id: impl Into<String>,
        version: impl Into<String>,
        declared_hash_uri: &str,
        exclusive_group: Option<String>,
        delta_bytes: Vec<u8>,
        staging_va: u64,
        staging_pku_key: u8,
        profile: HostProfile,
        requested_sandbox: CompartmentSandbox,
    ) -> Result<&StagedCraft, SomaDaemonError> {
        let craft_id = craft_id.into();
        let version = version.into();
        if craft_id.is_empty() || version.is_empty() {
            return Err(SomaDaemonError::CraftConflict(String::from(
                "craft_id and version must be non-empty",
            )));
        }

        if let Err(err) = requested_sandbox.verify_invariants() {
            self.violations_blocked += 1;
            return Err(err);
        }
        if requested_sandbox.base_pku_key != base_model.region.pku_key {
            self.violations_blocked += 1;
            return Err(SomaDaemonError::CompartmentPolicyViolation(String::from(
                "staging sandbox base_pku_key mismatch",
            )));
        }
        base_model.region.assert_sealed_ro()?;

        let expected = parse_hash_uri(declared_hash_uri)?;
        let actual = blake3_hash(&delta_bytes);
        if actual != expected {
            return Err(SomaDaemonError::InvalidHashUri(format!(
                "staged craft '{craft_id}' BLAKE3 mismatch: declared {declared_hash_uri}, actual {}",
                format_hash_uri(&actual)
            )));
        }
        let canonical_hash = format_hash_uri(&actual);
        let staging_region = UnifiedMemoryRegionDesc::new_sealed_ro(
            staging_va,
            delta_bytes.len() as u64,
            staging_pku_key,
            profile,
        )?;

        let entry = StagedCraft {
            craft_id: craft_id.clone(),
            version,
            hash_uri: canonical_hash,
            base_hash_uri: base_model.hash_uri.clone(),
            exclusive_group,
            delta_bytes,
            staging_region,
            sandbox: requested_sandbox,
            receipt: None,
        };
        self.staged.insert(craft_id.clone(), entry);
        Ok(self.staged.get(&craft_id).expect("just inserted"))
    }

    /// Runs an isolated verifier evaluation inside the compartment and attaches the resulting
    /// `soma.receipt/0.1` to the staged candidate.
    #[allow(clippy::too_many_arguments)]
    pub fn run_isolated_verifier(
        &mut self,
        craft_id: &str,
        base_model: &BaseModelSlot,
        suite_id: &str,
        verifier_id: &str,
        attestation_level: AttestationLevel,
        primary_metric: &str,
        baseline_metrics: BTreeMap<String, f64>,
        candidate_metrics: BTreeMap<String, f64>,
        issued_at: &str,
    ) -> Result<SomaReceipt, SomaDaemonError> {
        let staged = self.staged.get_mut(craft_id).ok_or_else(|| {
            SomaDaemonError::NotFound(format!("staged craft '{craft_id}' not found"))
        })?;
        if let Err(err) = staged.sandbox.verify_invariants() {
            self.violations_blocked += 1;
            return Err(err);
        }
        base_model.region.assert_sealed_ro()?;
        staged.staging_region.assert_sealed_ro()?;

        self.verifications_run += 1;

        let mut receipt = SomaReceipt {
            schema: String::from(SCHEMA_RECEIPT_V01),
            subject_name: staged.craft_id.clone(),
            subject_version: staged.version.clone(),
            subject_hash: staged.hash_uri.clone(),
            base_model_id: base_model.model_id.clone(),
            base_hash: base_model.hash_uri.clone(),
            suite_id: String::from(suite_id),
            suite_version: String::from("0.1.0"),
            attestation_level,
            verifier_id: String::from(verifier_id),
            sandbox_network: !staged.sandbox.no_net,
            sandbox_identity_write: !staged.sandbox.no_identity_write,
            sandbox_ro_base_weights: staged.sandbox.ro_base_weights,
            primary_metric: String::from(primary_metric),
            baseline_metrics,
            candidate_metrics,
            min_delta: self.policy.default_min_delta,
            max_regression: self.policy.default_max_regression,
            gate_passed: false,
            issued_at: String::from(issued_at),
        };
        receipt.gate_passed = receipt.evaluate_metrics_gate().is_ok();
        staged.receipt = Some(receipt.clone());
        Ok(receipt)
    }

    /// Attaches an externally produced (e.g. `AlienwareX17` verifier node) `soma.receipt/0.1`
    /// after validating compartment safety and subject/base bindings.
    pub fn attach_receipt(
        &mut self,
        craft_id: &str,
        base_model: &BaseModelSlot,
        receipt: SomaReceipt,
    ) -> Result<(), SomaDaemonError> {
        let staged = self.staged.get_mut(craft_id).ok_or_else(|| {
            SomaDaemonError::NotFound(format!("staged craft '{craft_id}' not found"))
        })?;
        receipt.verify_for_promotion(&staged.hash_uri, &base_model.hash_uri, &self.policy)?;
        staged.receipt = Some(receipt);
        Ok(())
    }

    /// Consumes a staged `.craft` candidate for epoch promotion ONLY if a valid passing
    /// `soma.receipt/0.1` is present and all compartment invariants still hold.
    pub fn take_verified_for_flip(
        &mut self,
        craft_id: &str,
        base_model: &BaseModelSlot,
        override_receipt: Option<&SomaReceipt>,
        profile: HostProfile,
    ) -> Result<CraftSlot, SomaDaemonError> {
        let staged = self.staged.get(craft_id).ok_or_else(|| {
            SomaDaemonError::NotFound(format!("staged craft '{craft_id}' not found"))
        })?;
        if let Err(err) = staged.sandbox.verify_invariants() {
            self.violations_blocked += 1;
            return Err(err);
        }
        base_model.region.assert_sealed_ro()?;
        staged.staging_region.assert_sealed_ro()?;

        let receipt = override_receipt
            .or(staged.receipt.as_ref())
            .ok_or_else(|| {
                SomaDaemonError::InvalidReceipt(format!(
                    "cannot flip staged craft '{craft_id}' without a passing soma.receipt/0.1"
                ))
            })?;
        receipt.verify_for_promotion(&staged.hash_uri, &base_model.hash_uri, &self.policy)?;

        let receipt_hash = receipt.content_hash_uri();
        let removed = self.staged.remove(craft_id).expect("checked present");
        CraftSlot::seal_ro(
            removed.craft_id,
            removed.version,
            &removed.hash_uri,
            &removed.base_hash_uri,
            removed.exclusive_group,
            removed.delta_bytes,
            removed.staging_region.base_va,
            removed.staging_region.pku_key,
            profile,
            receipt_hash,
        )
    }
}

// ---------------------------------------------------------------------------
// Minimal zero-dep JSON field extractors for `soma.receipt/0.1`
// ---------------------------------------------------------------------------

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn find_key_value_start<'a>(obj: &'a str, quoted_key: &str) -> Option<&'a str> {
    let mut rest = obj;
    while let Some(pos) = rest.find(quoted_key) {
        let after_key = rest[pos + quoted_key.len()..].trim_start();
        if let Some(after_colon) = after_key.strip_prefix(':') {
            return Some(after_colon.trim_start());
        }
        rest = &rest[pos + quoted_key.len()..];
    }
    None
}

fn extract_json_object<'a>(obj: &'a str, quoted_key: &str) -> Option<&'a str> {
    let val = find_key_value_start(obj, quoted_key)?;
    if !val.starts_with('{') {
        return None;
    }
    let bytes = val.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escape = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else if b == b'"' {
            in_str = true;
        } else if b == b'{' {
            depth += 1;
        } else if b == b'}' {
            depth -= 1;
            if depth == 0 {
                return Some(&val[..=i]);
            }
        }
        i += 1;
    }
    None
}

fn extract_json_str(obj: &str, quoted_key: &str) -> Option<String> {
    let val = find_key_value_start(obj, quoted_key)?;
    let rest = val.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        if c == '"' {
            return Some(out);
        }
        if c == '\\' {
            match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => out.push(other),
            }
        } else {
            out.push(c);
        }
    }
    None
}

fn extract_json_bool(obj: &str, quoted_key: &str) -> Option<bool> {
    let val = find_key_value_start(obj, quoted_key)?;
    if val.starts_with("true") {
        Some(true)
    } else if val.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn extract_json_f64(obj: &str, quoted_key: &str) -> Option<f64> {
    let val = find_key_value_start(obj, quoted_key)?;
    let end = val
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(val.len());
    if end == 0 {
        return None;
    }
    val[..end].parse::<f64>().ok()
}

fn parse_metrics_map(obj: &str) -> Result<BTreeMap<String, f64>, SomaDaemonError> {
    let inner = obj
        .trim()
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("malformed metrics object")))?
        .trim();
    let mut map = BTreeMap::new();
    if inner.is_empty() {
        return Ok(map);
    }
    for pair in inner.split(',') {
        let (k_raw, v_raw) = pair.split_once(':').ok_or_else(|| {
            SomaDaemonError::InvalidReceipt(String::from("malformed metric key:value"))
        })?;
        let key = k_raw
            .trim()
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .ok_or_else(|| SomaDaemonError::InvalidReceipt(String::from("metric key not quoted")))?;
        let val = v_raw
            .trim()
            .parse::<f64>()
            .map_err(|_| SomaDaemonError::InvalidReceipt(format!("invalid float for '{key}'")))?;
        map.insert(String::from(key), val);
    }
    Ok(map)
}
