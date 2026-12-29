// SPDX-License-Identifier: Apache-2.0
//! Cross-spine knowledge capsules, stigmergic tension tickets, and replay
//! witness quorum verification (`#![no_std]` + `alloc`, zero external dependencies).
//!
//! Canonical wire and BLAKE3 content-hash schemas shared across heterogeneous
//! compute spines (e.g., Apple Silicon unified memory and discrete 8 GiB CUDA
//! nodes) with deterministic fixed-point arithmetic and length-prefixed
//! framing streamed directly into [`Blake3Hasher`].

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::blake3::{format_blake3, parse_blake3, Blake3Hasher};

/// Schema identifier for `soma.capsule/0.1` documents.
pub const CAPSULE_SCHEMA: &str = "soma.capsule/0.1";

/// Schema identifier for `soma.tension_ticket/0.1` documents.
pub const TENSION_TICKET_SCHEMA: &str = "soma.tension_ticket/0.1";

/// Schema identifier for `soma.witness/0.1` documents.
pub const WITNESS_SCHEMA: &str = "soma.witness/0.1";

/// Cryptographically bound verification trace showing that a knowledge capsule
/// passed a bounded evaluation suite on a deterministic input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceProof {
    pub input_hash: String,
    pub trace_hash: String,
    pub verdict_passed: bool,
    pub suite_id: String,
}

/// Spine-agnostic cross-node knowledge currency transferred between nodes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedKnowledgeCapsule {
    pub schema: String,
    pub capsule_id: String,
    pub source_arch: String,
    pub egm_16kb_hash: String,
    pub handbook_rules: Vec<String>,
    pub verified_traces: Vec<TraceProof>,
    pub publisher_key: String,
    pub signature_hex: String,
}

impl VerifiedKnowledgeCapsule {
    /// Deterministic BLAKE3 content hash over all canonical fields (excluding
    /// `signature_hex`), formatted as `"blake3:<64-hex>"`.
    pub fn content_hash(&self) -> String {
        let mut hasher = Blake3Hasher::new();
        hash_str(&mut hasher, "soma.capsule.content_hash/0.1");
        hash_str(&mut hasher, &self.schema);
        hash_str(&mut hasher, &self.capsule_id);
        hash_str(&mut hasher, &self.source_arch);
        hash_str(&mut hasher, &self.egm_16kb_hash);
        hash_str_slice(&mut hasher, &self.handbook_rules);

        hasher.update(&(self.verified_traces.len() as u64).to_le_bytes());
        for trace in &self.verified_traces {
            hash_str(&mut hasher, &trace.input_hash);
            hash_str(&mut hasher, &trace.trace_hash);
            hasher.update(&[u8::from(trace.verdict_passed)]);
            hash_str(&mut hasher, &trace.suite_id);
        }

        hash_str(&mut hasher, &self.publisher_key);
        format_blake3(&hasher.finalize())
    }

    /// Fail-closed validation of capsule schema, identifier, canonical EGM
    /// `blake3:<64-hex>` digest, and passing trace proof requirement.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != CAPSULE_SCHEMA {
            return Err(format!(
                "invalid capsule: schema {:?} does not match expected {CAPSULE_SCHEMA:?}",
                self.schema
            ));
        }
        if self.capsule_id.trim().is_empty() {
            return Err(String::from("invalid capsule: capsule_id must be non-empty"));
        }
        if self.source_arch.trim().is_empty() {
            return Err(String::from(
                "invalid capsule: source_arch must be non-empty",
            ));
        }
        if self.publisher_key.trim().is_empty() {
            return Err(String::from(
                "invalid capsule: publisher_key must be non-empty",
            ));
        }
        if parse_blake3(&self.egm_16kb_hash).is_err() {
            return Err(format!(
                "invalid capsule: egm_16kb_hash {:?} is not a valid blake3:<64-hex> digest",
                self.egm_16kb_hash
            ));
        }
        let has_valid_passing_trace = self.verified_traces.iter().any(|t| {
            t.verdict_passed
                && !t.suite_id.trim().is_empty()
                && parse_blake3(&t.input_hash).is_ok()
                && parse_blake3(&t.trace_hash).is_ok()
        });
        if !has_valid_passing_trace {
            return Err(String::from(
                "invalid capsule: at least one passing TraceProof with valid blake3 digests and suite_id is required",
            ));
        }
        Ok(())
    }
}

/// Stigmergic tension ticket posted when a node detects an unresolved failure
/// or high-energy subgraph that another node may claim and settle with a
/// [`VerifiedKnowledgeCapsule`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensionTicket {
    pub schema: String,
    pub ticket_id: String,
    pub domain: String,
    pub subgraph_hash: String,
    pub failure_hash: String,
    /// Fixed-point milli-units for deterministic hashing across architectures.
    pub tension_energy_milli: u32,
    pub required_organ_tags: Vec<String>,
    pub claimed_by: Option<String>,
    pub settled_capsule_hash: Option<String>,
}

impl TensionTicket {
    /// Deterministic BLAKE3 digest over `(schema, domain, subgraph_hash,
    /// failure_hash, tension_energy_milli, required_organ_tags)`.
    pub fn ticket_hash(&self) -> String {
        let mut hasher = Blake3Hasher::new();
        hash_str(&mut hasher, "soma.tension_ticket.hash/0.1");
        hash_str(&mut hasher, &self.schema);
        hash_str(&mut hasher, &self.domain);
        hash_str(&mut hasher, &self.subgraph_hash);
        hash_str(&mut hasher, &self.failure_hash);
        hasher.update(&self.tension_energy_milli.to_le_bytes());
        hash_str_slice(&mut hasher, &self.required_organ_tags);
        format_blake3(&hasher.finalize())
    }

    /// Returns `true` when the ticket is neither claimed nor settled.
    pub fn is_open(&self) -> bool {
        self.claimed_by.is_none() && self.settled_capsule_hash.is_none()
    }
}

/// Quorum-gated promotion stage for a [`VerifiedKnowledgeCapsule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PromotionStage {
    Canary,
    Beta,
    Stable,
}

/// Independent deterministic replay attestation (`schema = "soma.witness/0.1"`)
/// emitted by an auditor node after re-running a capsule in a bounded sandbox.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayWitness {
    pub capsule_hash: String,
    pub auditor_id: String,
    pub hardware_profile: String,
    pub sandbox_kind: String,
    /// Reproduced pass rate in basis points (`0..=10000`).
    pub reproduced_pass_bps: u32,
    pub receipt_hash: String,
    pub signature_hex: String,
}

impl ReplayWitness {
    /// Deterministic BLAKE3 digest over the canonical witness attestation
    /// fields (excluding `signature_hex`), prefixed with `soma.witness/0.1`.
    pub fn witness_hash(&self) -> String {
        let mut hasher = Blake3Hasher::new();
        hash_str(&mut hasher, WITNESS_SCHEMA);
        hash_str(&mut hasher, &self.capsule_hash);
        hash_str(&mut hasher, &self.auditor_id);
        hash_str(&mut hasher, &self.hardware_profile);
        hash_str(&mut hasher, &self.sandbox_kind);
        hasher.update(&self.reproduced_pass_bps.to_le_bytes());
        hash_str(&mut hasher, &self.receipt_hash);
        format_blake3(&hasher.finalize())
    }
}

/// Evaluates the [`PromotionStage`] of `capsule_hash` from independent replay
/// witnesses by counting **distinct** non-empty trimmed `auditor_id`s whose
/// `capsule_hash` matches and `reproduced_pass_bps` is within `0..=10000` and
/// at least `min_pass_bps`:
/// - `0` distinct auditors -> [`PromotionStage::Canary`]
/// - `1..=2` distinct auditors -> [`PromotionStage::Beta`]
/// - `>= 3` distinct auditors -> [`PromotionStage::Stable`]
pub fn evaluate_quorum_stage(
    witnesses: &[ReplayWitness],
    capsule_hash: &str,
    min_pass_bps: u32,
) -> PromotionStage {
    if parse_blake3(capsule_hash).is_err() || min_pass_bps > 10_000 {
        return PromotionStage::Canary;
    }
    let mut distinct_auditors: BTreeSet<&str> = BTreeSet::new();
    for witness in witnesses {
        let auditor = witness.auditor_id.trim();
        if witness.capsule_hash == capsule_hash
            && !auditor.is_empty()
            && parse_blake3(&witness.receipt_hash).is_ok()
            && witness.reproduced_pass_bps <= 10_000
            && witness.reproduced_pass_bps >= min_pass_bps
        {
            distinct_auditors.insert(auditor);
        }
    }

    match distinct_auditors.len() {
        0 => PromotionStage::Canary,
        1 | 2 => PromotionStage::Beta,
        _ => PromotionStage::Stable,
    }
}

#[inline]
fn hash_str(hasher: &mut Blake3Hasher, s: &str) {
    let bytes = s.as_bytes();
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

#[inline]
fn hash_str_slice(hasher: &mut Blake3Hasher, items: &[String]) {
    hasher.update(&(items.len() as u64).to_le_bytes());
    for item in items {
        hash_str(hasher, item);
    }
}
