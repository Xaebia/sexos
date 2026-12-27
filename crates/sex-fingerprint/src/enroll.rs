// SPDX-License-Identifier: GPL-3.0-only
//! Multi-sample fingerprint enrollment and 1:N verification.

use alloc::string::String;
use alloc::vec::Vec;
use crate::protocol::{FingerprintError, RawImage};
use crate::template::{extract_template, match_templates, FingerprintTemplate};

/// Default minimum score (`0..=1000`) required for a 1:N biometric match.
pub const DEFAULT_MATCH_THRESHOLD: u16 = 550;

/// Minimum similarity score required between samples during enrollment of one finger.
pub const ENROLL_CONSISTENCY_THRESHOLD: u16 = 400;

/// An enrolled finger record containing multiple captured templates for shift coverage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnrolledPrint {
    pub finger_id: u32,
    pub label: String,
    pub templates: Vec<FingerprintTemplate>,
}

/// Result of a successful 1:N match verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchResult {
    pub finger_id: u32,
    pub label: String,
    pub score: u16,
}

/// Progress update returned by [`EnrollmentSession::add_sample`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnrollProgress {
    pub collected: u8,
    pub required: u8,
    pub complete: bool,
    pub last_quality: u8,
}

/// Interactive multi-capture enrollment session for a single finger.
pub struct EnrollmentSession {
    finger_id: u32,
    label: String,
    required_samples: u8,
    templates: Vec<FingerprintTemplate>,
}

impl EnrollmentSession {
    pub fn new(finger_id: u32, label: &str, required_samples: u8) -> Self {
        Self {
            finger_id,
            label: String::from(label),
            required_samples: required_samples.max(1),
            templates: Vec::new(),
        }
    }

    /// Add one captured raw image to the enrollment session.
    pub fn add_sample(&mut self, img: &RawImage) -> Result<EnrollProgress, FingerprintError> {
        if self.templates.len() >= self.required_samples as usize {
            return Ok(EnrollProgress {
                collected: self.required_samples,
                required: self.required_samples,
                complete: true,
                last_quality: self.templates.last().map_or(0, |t| t.quality),
            });
        }
        let tpl = extract_template(img)?;
        if let Some(first) = self.templates.first() {
            if match_templates(first, &tpl) < ENROLL_CONSISTENCY_THRESHOLD {
                return Err(FingerprintError::EnrollmentConflict);
            }
        }
        let q = tpl.quality;
        self.templates.push(tpl);
        let collected = self.templates.len() as u8;
        Ok(EnrollProgress {
            collected,
            required: self.required_samples,
            complete: collected >= self.required_samples,
            last_quality: q,
        })
    }

    pub fn is_complete(&self) -> bool {
        self.templates.len() >= self.required_samples as usize
    }

    /// Finalize and emit the [`EnrolledPrint`] once enough consistent samples are collected.
    pub fn finish(self) -> Result<EnrolledPrint, FingerprintError> {
        if self.templates.len() < self.required_samples as usize {
            return Err(FingerprintError::EnrollmentIncomplete);
        }
        Ok(EnrolledPrint {
            finger_id: self.finger_id,
            label: self.label,
            templates: self.templates,
        })
    }
}

/// Verify a captured probe image against an enrolled database of fingers (1:N match).
pub fn verify_image_1_to_n(
    probe_img: &RawImage,
    database: &[EnrolledPrint],
    min_score: u16,
) -> Result<Option<MatchResult>, FingerprintError> {
    if database.is_empty() {
        return Err(FingerprintError::NotEnrolled);
    }
    let probe = extract_template(probe_img)?;
    Ok(verify_template_1_to_n(&probe, database, min_score))
}

/// Verify an already-extracted probe template against an enrolled database (1:N match).
pub fn verify_template_1_to_n(
    probe: &FingerprintTemplate,
    database: &[EnrolledPrint],
    min_score: u16,
) -> Option<MatchResult> {
    let mut best: Option<MatchResult> = None;
    for entry in database {
        let mut entry_best = 0u16;
        for tpl in &entry.templates {
            entry_best = entry_best.max(match_templates(probe, tpl));
        }
        if entry_best >= min_score && best.as_ref().is_none_or(|b| entry_best > b.score) {
            best = Some(MatchResult {
                finger_id: entry.finger_id,
                label: entry.label.clone(),
                score: entry_best,
            });
        }
    }
    best
}
