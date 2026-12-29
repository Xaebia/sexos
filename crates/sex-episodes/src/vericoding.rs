// SPDX-License-Identifier: GPL-3.0-only
//! Native Rust CoT-Proxy (`arXiv:2611.33148`) and vericoding training-episode gate.
//!
//! Validates verified coding/repair trajectories for on-device Soma/Zebra training:
//! - Hard verifier gate (`verifier_passed == true`)
//! - Empty-field and zero-signal diff rejection
//! - Secret and PII pattern scrubbing
//! - Deterministic `0..=100` integer quality scoring
//! - Deterministic 64-bit FNV-1a content fingerprinting for O(1) deduplication

#![forbid(unsafe_code)]

const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

const SECRET_PII_PATTERNS: &[&str] = &[
    "ghp_",
    "github_pat_",
    "sk-",
    "AIza",
    "AKIA",
    "BEGIN PRIVATE KEY",
    "/Users/",
    "/home/",
];

/// A structured vericoding / CoT-Proxy training episode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VericodingEpisode<'a> {
    pub task: &'a str,
    pub reasoning_summary: &'a str,
    pub verifier_cmd: &'a str,
    pub verifier_passed: bool,
    pub repaired: bool,
    pub diff_lines_added: u32,
    pub diff_lines_deleted: u32,
    pub formal_spec_present: bool,
}

impl<'a> VericodingEpisode<'a> {
    /// Computes a deterministic 64-bit FNV-1a content fingerprint for O(1)
    /// on-device deduplication.
    pub fn fingerprint(&self) -> u64 {
        content_fingerprint(self)
    }
}

/// Deterministic integer quality score in `0..=100`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QualityScore(u8);

impl QualityScore {
    /// Maximum possible quality score.
    pub const MAX: u8 = 100;

    /// Creates a `QualityScore` clamped to `0..=100`.
    #[inline]
    pub const fn new(score: u8) -> Self {
        Self(if score > Self::MAX { Self::MAX } else { score })
    }

    /// Returns the underlying integer score in `0..=100`.
    #[inline]
    pub const fn get(self) -> u8 {
        self.0
    }
}

impl From<QualityScore> for u8 {
    #[inline]
    fn from(score: QualityScore) -> Self {
        score.0
    }
}

/// Reason an episode was rejected by the on-device training gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RejectReason {
    /// Hard verifier gate failed (`verifier_passed == false`).
    Unverified,
    /// `task` is empty or whitespace-only.
    EmptyTask,
    /// `reasoning_summary` is empty or whitespace-only.
    EmptyReasoning,
    /// `verifier_cmd` is empty or whitespace-only.
    EmptyVerifierCommand,
    /// Zero-signal diff (`diff_lines_added == 0 && diff_lines_deleted == 0`).
    EmptyDiff,
    /// Suspicious secret or PII pattern detected in episode text.
    SecretOrPiiDetected(&'static str),
}

/// Validates a [`VericodingEpisode`] for on-device Soma/Zebra training and
/// returns its deterministic [`QualityScore`] (`0..=100`).
pub fn validate_for_training(episode: &VericodingEpisode<'_>) -> Result<QualityScore, RejectReason> {
    if !episode.verifier_passed {
        return Err(RejectReason::Unverified);
    }

    if episode.task.trim().is_empty() {
        return Err(RejectReason::EmptyTask);
    }

    if episode.reasoning_summary.trim().is_empty() {
        return Err(RejectReason::EmptyReasoning);
    }

    if episode.verifier_cmd.trim().is_empty() {
        return Err(RejectReason::EmptyVerifierCommand);
    }

    if episode.diff_lines_added == 0 && episode.diff_lines_deleted == 0 {
        return Err(RejectReason::EmptyDiff);
    }

    for field in [
        episode.task,
        episode.reasoning_summary,
        episode.verifier_cmd,
    ] {
        if let Some(pattern) = detect_secret_or_pii(field) {
            return Err(RejectReason::SecretOrPiiDetected(pattern));
        }
    }

    Ok(compute_quality_score(episode))
}

/// Computes a deterministic 64-bit FNV-1a content fingerprint for O(1)
/// on-device deduplication.
pub fn content_fingerprint(episode: &VericodingEpisode<'_>) -> u64 {
    let mut hash = FNV1A_64_OFFSET_BASIS;
    hash = fnv1a_feed_str(hash, episode.task);
    hash = fnv1a_feed_str(hash, episode.reasoning_summary);
    hash = fnv1a_feed_str(hash, episode.verifier_cmd);
    hash = fnv1a_feed_bytes(
        hash,
        &[
            u8::from(episode.verifier_passed),
            u8::from(episode.repaired),
            u8::from(episode.formal_spec_present),
        ],
    );
    hash = fnv1a_feed_bytes(hash, &episode.diff_lines_added.to_le_bytes());
    hash = fnv1a_feed_bytes(hash, &episode.diff_lines_deleted.to_le_bytes());
    hash
}

fn detect_secret_or_pii(text: &str) -> Option<&'static str> {
    if let Some(pattern) = SECRET_PII_PATTERNS
        .iter()
        .copied()
        .find(|&pattern| text.contains(pattern))
    {
        return Some(pattern);
    }

    if detect_pem_private_key(text) {
        return Some("BEGIN PRIVATE KEY");
    }

    None
}

fn detect_pem_private_key(text: &str) -> bool {
    for line in text.lines() {
        let mut rest = line;
        while let Some((_, after_begin)) = rest.split_once("BEGIN ") {
            if after_begin.contains("PRIVATE KEY") {
                return true;
            }
            rest = after_begin;
        }
    }
    false
}

fn compute_quality_score(episode: &VericodingEpisode<'_>) -> QualityScore {
    // Tiered integer scoring guarantees strict ordering:
    // verified repair + formal spec (86..=100) > verified repair (66..=80) > basic pass (36..=50).
    let base: u8 = 35;
    let repair_bonus: u8 = if episode.repaired { 30 } else { 0 };
    let formal_bonus: u8 = if episode.formal_spec_present { 20 } else { 0 };

    let total_diff = episode
        .diff_lines_added
        .saturating_add(episode.diff_lines_deleted);
    let diff_bonus: u8 = match total_diff {
        1..=40 => 10,
        41..=120 => 7,
        121..=300 => 4,
        301..=800 => 1,
        _ => 0,
    };

    let reasoning_len = episode.reasoning_summary.trim().len();
    let reasoning_bonus: u8 = if reasoning_len >= 120 {
        5
    } else if reasoning_len >= 40 {
        3
    } else {
        1
    };

    let total = base
        .saturating_add(repair_bonus)
        .saturating_add(formal_bonus)
        .saturating_add(diff_bonus)
        .saturating_add(reasoning_bonus);

    QualityScore::new(total)
}

#[inline]
fn fnv1a_feed_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_64_PRIME);
    }
    hash
}

#[inline]
fn fnv1a_feed_str(mut hash: u64, s: &str) -> u64 {
    let len_bytes = (s.len() as u64).to_le_bytes();
    hash = fnv1a_feed_bytes(hash, &len_bytes);
    hash = fnv1a_feed_bytes(hash, &[0xff]);
    fnv1a_feed_bytes(hash, s.as_bytes())
}
