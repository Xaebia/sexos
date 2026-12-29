// SPDX-License-Identifier: Apache-2.0
//! Deterministic promotion policy gate and curiosity ticket verification
//! (`#![no_std]` + `alloc`, zero external dependencies).
//!
//! Enforces fail-closed checks over curiosity tickets, candidate capsule
//! metadata, source domain allowlists, mutation scopes, and simulation verdicts
//! before routing a candidate to [`ApprovalTier::AutoPromote`],
//! [`ApprovalTier::StageAndNotify`], or [`ApprovalTier::RequireHumanSignoff`].

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::blake3::{format_blake3, parse_blake3, Blake3Hasher};

const DEFAULT_ALLOWED_DOMAINS: [&str; 6] = [
    "github.com",
    "docs.rs",
    "arxiv.org",
    "rust-lang.org",
    "wiki.osdev.org",
    "developer.apple.com",
];

/// Origin classification for a curiosity-driven foraging ticket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceTier {
    Tier1JepaSurprise,
    Tier2EgmUnsettled,
    Tier3TensionSpike,
}

/// Verification mechanism bound to a curiosity ticket or candidate capsule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifierKind {
    CargoTest,
    QemuProbe,
    FormalInvariant,
    SubjectiveText,
}

/// Target state boundary modified by a candidate capsule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MutationScope {
    Egm16Kb,
    CraftCapsule,
    CrossDomainRules,
    HandbookAxioms,
    SoulMd,
    Tier0Spine,
}

/// Deterministic routing decision emitted by [`PolicyGate::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalTier {
    AutoPromote,
    StageAndNotify,
    RequireHumanSignoff,
}

/// Content-addressed curiosity signal requesting bounded foraging and replay.
#[derive(Debug, Clone, PartialEq)]
pub struct CuriosityTicket {
    pub ticket_id: String,
    pub source_tier: SourceTier,
    pub surprise_score: f32,
    pub subgraph_hash: String,
    pub failure_signature: String,
    pub epoch_id: String,
    pub domain_tags: Vec<String>,
    pub verifier_kind: VerifierKind,
}

impl CuriosityTicket {
    /// Computes the deterministic BLAKE3 ticket identifier over
    /// `(subgraph_hash, failure_signature, epoch_id)` using length-prefixed
    /// framing streamed into [`Blake3Hasher`], formatted as `"blake3:<64-hex>"`.
    pub fn compute_id(subgraph_hash: &str, failure_signature: &str, epoch_id: &str) -> String {
        let mut hasher = Blake3Hasher::new();
        hash_str(&mut hasher, "soma.curiosity_ticket.id/0.1");
        hash_str(&mut hasher, subgraph_hash);
        hash_str(&mut hasher, failure_signature);
        hash_str(&mut hasher, epoch_id);
        format_blake3(&hasher.finalize())
    }

    /// Constructs a [`CuriosityTicket`] with its `ticket_id` bound via
    /// [`CuriosityTicket::compute_id`].
    pub fn new(
        source_tier: SourceTier,
        surprise_score: f32,
        subgraph_hash: String,
        failure_signature: String,
        epoch_id: String,
        domain_tags: Vec<String>,
        verifier_kind: VerifierKind,
    ) -> Self {
        let ticket_id = Self::compute_id(&subgraph_hash, &failure_signature, &epoch_id);
        Self {
            ticket_id,
            source_tier,
            surprise_score,
            subgraph_hash,
            failure_signature,
            epoch_id,
            domain_tags,
            verifier_kind,
        }
    }
}

/// Metadata describing a candidate capsule submitted for promotion gating.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapsuleMetadata {
    pub capsule_hash: String,
    pub source_domain: String,
    pub mutation_scope: MutationScope,
    pub verifier_kind: VerifierKind,
    pub verifier_passed: bool,
    pub compute_minutes: u32,
    pub sanitization_clean: bool,
}

/// Locked-split simulation verdict for a candidate capsule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimVerdict {
    pub locked_split_delta_bps: i32,
    pub max_regression_bps: u32,
    pub passed: bool,
}

/// Outcome of [`PolicyGate::evaluate`] with an explanatory reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyDecision {
    pub tier: ApprovalTier,
    pub reason: String,
}

/// Fail-closed policy gate governing curiosity-driven promotions.
#[derive(Debug, Clone, PartialEq)]
pub struct PolicyGate {
    pub allowed_domains: Vec<String>,
    pub max_auto_compute_minutes: u32,
    pub min_surprise_for_forage: f32,
}

impl Default for PolicyGate {
    fn default() -> Self {
        Self {
            allowed_domains: DEFAULT_ALLOWED_DOMAINS
                .iter()
                .map(|d| String::from(*d))
                .collect(),
            max_auto_compute_minutes: 15,
            min_surprise_for_forage: 0.25,
        }
    }
}

impl PolicyGate {
    /// Creates a [`PolicyGate`] with default allowlisted domains, compute
    /// budget (`15` minutes), and forage surprise threshold (`0.25`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when both `min_surprise_for_forage` and
    /// `ticket.surprise_score` are finite, `min_surprise_for_forage >= 0.0`,
    /// and `surprise_score` meets or exceeds `min_surprise_for_forage`.
    pub fn should_forage(&self, ticket: &CuriosityTicket) -> bool {
        self.min_surprise_for_forage.is_finite()
            && self.min_surprise_for_forage >= 0.0
            && ticket.surprise_score.is_finite()
            && ticket.surprise_score >= self.min_surprise_for_forage
    }

    /// Checks whether `domain` is an exact ASCII case-insensitive host match or
    /// strict subdomain match (e.g. `raw.github.com` matches `github.com`,
    /// while `evil-github.com` is rejected) without heap allocation.
    pub fn is_domain_allowed(&self, domain: &str) -> bool {
        if !is_valid_host(domain) {
            return false;
        }

        self.allowed_domains.iter().any(|entry| {
            if !is_valid_host(entry) {
                return false;
            }
            if domain.eq_ignore_ascii_case(entry) {
                return true;
            }
            let d_len = domain.len();
            let e_len = entry.len();
            d_len > e_len
                && domain.as_bytes()[d_len - e_len - 1] == b'.'
                && domain[d_len - e_len..].eq_ignore_ascii_case(entry)
        })
    }

    /// Evaluates `ticket`, `candidate`, and `sim_report` under fail-closed
    /// deterministic rules.
    pub fn evaluate(
        &self,
        ticket: &CuriosityTicket,
        candidate: &CapsuleMetadata,
        sim_report: &SimVerdict,
    ) -> PolicyDecision {
        if parse_blake3(&ticket.subgraph_hash).is_err() {
            return signoff("ticket subgraph_hash must be a valid blake3:<64-hex> digest");
        }

        if !ticket.surprise_score.is_finite() {
            return signoff("ticket surprise_score must be finite");
        }

        let expected_id = CuriosityTicket::compute_id(
            &ticket.subgraph_hash,
            &ticket.failure_signature,
            &ticket.epoch_id,
        );
        if ticket.ticket_id != expected_id {
            return signoff("ticket_id mismatch against canonical BLAKE3 digest");
        }

        if parse_blake3(&candidate.capsule_hash).is_err() {
            return signoff("candidate capsule_hash must be a valid blake3:<64-hex> digest");
        }

        if !candidate.sanitization_clean {
            return signoff("candidate failed deterministic sanitization check");
        }

        if candidate.verifier_kind == VerifierKind::SubjectiveText
            || ticket.verifier_kind == VerifierKind::SubjectiveText
        {
            return signoff("SubjectiveText verifier requires human signoff");
        }

        if !candidate.verifier_passed {
            return signoff("deterministic verifier did not pass");
        }

        if matches!(
            candidate.mutation_scope,
            MutationScope::HandbookAxioms | MutationScope::SoulMd | MutationScope::Tier0Spine
        ) {
            return signoff(format!(
                "restricted mutation scope {:?} requires human signoff",
                candidate.mutation_scope
            ));
        }

        if !self.is_domain_allowed(&candidate.source_domain) {
            return signoff(format!(
                "source domain {:?} is not in the allowlist",
                candidate.source_domain
            ));
        }

        if !sim_report.passed
            || sim_report.max_regression_bps > 0
            || sim_report.locked_split_delta_bps < 0
        {
            return signoff(format!(
                "simulation verdict failed or regressed (passed={}, delta_bps={}, max_regression_bps={})",
                sim_report.passed,
                sim_report.locked_split_delta_bps,
                sim_report.max_regression_bps
            ));
        }

        match candidate.mutation_scope {
            MutationScope::CrossDomainRules => PolicyDecision {
                tier: ApprovalTier::StageAndNotify,
                reason: String::from(
                    "CrossDomainRules staged for review despite passing deterministic checks",
                ),
            },
            MutationScope::Egm16Kb | MutationScope::CraftCapsule => {
                if candidate.compute_minutes > self.max_auto_compute_minutes {
                    PolicyDecision {
                        tier: ApprovalTier::StageAndNotify,
                        reason: format!(
                            "compute_minutes ({}) exceeds max_auto_compute_minutes ({})",
                            candidate.compute_minutes, self.max_auto_compute_minutes
                        ),
                    }
                } else {
                    PolicyDecision {
                        tier: ApprovalTier::AutoPromote,
                        reason: String::from(
                            "all deterministic checks, allowlist, compute bound, and zero-regression verdict satisfied",
                        ),
                    }
                }
            }
            MutationScope::HandbookAxioms | MutationScope::SoulMd | MutationScope::Tier0Spine => {
                signoff("restricted mutation scope requires human signoff")
            }
        }
    }
}

#[inline]
fn signoff(reason: impl Into<String>) -> PolicyDecision {
    PolicyDecision {
        tier: ApprovalTier::RequireHumanSignoff,
        reason: reason.into(),
    }
}

#[inline]
fn is_valid_host(host: &str) -> bool {
    if host.is_empty() || host.len() > 253 {
        return false;
    }
    host.split('.').all(|label| {
        !label.is_empty()
            && label.len() <= 63
            && !label.starts_with('-')
            && !label.ends_with('-')
            && label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    })
}

#[inline]
fn hash_str(hasher: &mut Blake3Hasher, s: &str) {
    let bytes = s.as_bytes();
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}
