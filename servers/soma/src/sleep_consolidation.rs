// SPDX-License-Identifier: GPL-3.0-only
//! Real `soma sleep` consolidation pipeline (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`).
//!
//! Coordinates:
//! - Strict verification gating (`verified == false` NEVER mutates weights, curvature, or engram),
//! - `DiagonalCurvature` sensitivity tracking & top-`k` null-space `protected_mask` freezing,
//! - Online `Stratum0Jepa` transition consolidation,
//! - Verified `(cue, winning_action, rejected_trap)` folding into `HolographicEngramBank` and
//!   `ContinuumMemorySystem`,
//! - `HomeostasisGuard` safety gating (refuses to seal certificate if `Rollback` triggers),
//! - Cryptographic `SOMA-PC1` [`ProofCertificate`] sealing onto `SomaDaemon::cert_chain`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::crypto::{blake3_hash, DIGEST_LEN};
use crate::daemon::SomaDaemon;
use crate::engram::{DEFAULT_CLEANUP_ITERS, DEFAULT_CONTRASTIVE_ALPHA};
use crate::error::SomaDaemonError;
use crate::homeostasis::HomeostasisAction;
use crate::retro_ring::{LoopClosureReport, RetroactiveLoopRing};
use crate::spectral_craft::{sqrt_f32, SKILL_M};
use crate::stratum0_jepa::{D_A, D_Z};

/// Default number of highest-curvature latent coordinates protected across sleep cycles.
pub const DEFAULT_PROTECTED_TOP_K: usize = 2;
/// `ProofCertificate::domain` identifier assigned to `soma sleep` consolidation seals.
pub const SLEEP_CERT_DOMAIN: u8 = 0;
/// `ProofCertificate::verifier_flags` bit marking a verified `soma sleep` consolidation batch.
pub const SLEEP_VERIFIED_FLAG: u32 = 1 << 0;

const SLEEP_ARTIFACT_TAG: &[u8] = b"soma.sleep/1.0";

/// A single recorded experience episode submitted to `SomaDaemon::run_sleep_consolidation`.
#[derive(Clone, Debug, PartialEq)]
pub struct SleepEpisode {
    pub cue: String,
    pub winning_action: String,
    pub rejected_trap: Option<String>,
    pub z_t: [f32; D_Z],
    pub a_t: [f32; D_A],
    pub z_next: [f32; D_Z],
    pub verified: bool,
}

/// Summary report returned by [`SomaDaemon::run_sleep_consolidation`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SleepConsolidationReport {
    pub episodes_folded: usize,
    pub before_mean_surprise: f32,
    pub after_mean_surprise: f32,
    pub cert_sealed: bool,
    pub cert_digest: Option<[u8; DIGEST_LEN]>,
}

/// Explicit loop-closure anchor observation applied during
/// [`SomaDaemon::consolidate_with_loop_closure`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoopClosureObservation {
    /// Index in the submitted `episodes` slice after which the anchor is re-observed.
    pub at_episode: usize,
    /// Earlier epoch in the [`RetroactiveLoopRing`] matching the revisited anchor.
    pub anchor_epoch: u64,
    /// Observed anchor latent state.
    pub observed_z: [f32; D_Z],
    /// Strictly positive finite observation variance for the closure measurement.
    pub obs_variance: f32,
}

/// Combined report returned by [`SomaDaemon::consolidate_with_loop_closure`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SleepLoopClosureReport {
    /// Inner `soma sleep` consolidation and `SOMA-PC1` certificate report.
    pub consolidation: SleepConsolidationReport,
    /// Mean `Stratum0Jepa` surprise on raw verified episodes before loop closure.
    pub raw_before_mean_surprise: f32,
    /// Total retroactive loop closures applied prior to replay.
    pub closures_applied: usize,
    /// Metrics from the most recent applied closure, if any.
    pub last_closure: Option<LoopClosureReport>,
}

#[inline]
fn all_finite(xs: &[f32]) -> bool {
    xs.iter().all(|x| x.is_finite())
}

#[inline]
fn cue_anchor_hash(cue: &str) -> u64 {
    if cue.is_empty() {
        return 0;
    }
    let digest = blake3_hash(cue.as_bytes());
    u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

#[inline]
fn approx_chained(prev_next: &[f32; D_Z], curr_t: &[f32; D_Z]) -> bool {
    for i in 0..D_Z {
        let diff = prev_next[i] - curr_t[i];
        if !diff.is_finite() || diff > 1.0e-5 || diff < -1.0e-5 {
            return false;
        }
    }
    true
}

#[inline]
fn l2_error_and_grad(z_hat: &[f32; D_Z], z_next: &[f32; D_Z]) -> (f32, [f32; D_Z]) {
    let mut grad = [0.0_f32; D_Z];
    let mut sq = 0.0_f32;
    for i in 0..D_Z {
        let e = z_hat[i] - z_next[i];
        grad[i] = e;
        sq += e * e;
    }
    (sqrt_f32(sq), grad)
}

#[inline]
fn f32_to_q16_i32(v: f32) -> i32 {
    if !v.is_finite() {
        return 0;
    }
    let scaled = (v as f64) * 65_536.0;
    if scaled >= i32::MAX as f64 {
        i32::MAX
    } else if scaled <= i32::MIN as f64 {
        i32::MIN
    } else if scaled >= 0.0 {
        (scaled + 0.5) as i32
    } else {
        (scaled - 0.5) as i32
    }
}

fn compute_sleep_artifact_hash(
    epoch: u64,
    episodes_folded: usize,
    jepa_snapshot: &[u8],
    verified: &[&SleepEpisode],
) -> [u8; DIGEST_LEN] {
    let mut buf = Vec::with_capacity(
        SLEEP_ARTIFACT_TAG.len() + 8 + 8 + jepa_snapshot.len() + verified.len() * 32,
    );
    buf.extend_from_slice(SLEEP_ARTIFACT_TAG);
    buf.extend_from_slice(&epoch.to_le_bytes());
    buf.extend_from_slice(&(episodes_folded as u64).to_le_bytes());
    buf.extend_from_slice(jepa_snapshot);
    for ep in verified {
        let cue_b = ep.cue.as_bytes();
        let act_b = ep.winning_action.as_bytes();
        buf.extend_from_slice(&(cue_b.len() as u32).to_le_bytes());
        buf.extend_from_slice(cue_b);
        buf.extend_from_slice(&(act_b.len() as u32).to_le_bytes());
        buf.extend_from_slice(act_b);
        match ep.rejected_trap.as_deref() {
            Some(trap) => {
                buf.push(1);
                let tb = trap.as_bytes();
                buf.extend_from_slice(&(tb.len() as u32).to_le_bytes());
                buf.extend_from_slice(tb);
            }
            None => buf.push(0),
        }
    }
    blake3_hash(&buf)
}

impl SomaDaemon {
    /// Consolidates verified experience episodes into `Stratum0Jepa`, `DiagonalCurvature`,
    /// `HolographicEngramBank`, and `ContinuumMemorySystem`, then seals a BLAKE3-chained
    /// `ProofCertificate` (`SOMA-PC1`) if `HomeostasisGuard` approves.
    pub fn run_sleep_consolidation(
        &mut self,
        epoch: u64,
        episodes: &[SleepEpisode],
        lr: f32,
    ) -> SleepConsolidationReport {
        let verified: Vec<&SleepEpisode> = episodes.iter().filter(|e| e.verified).collect();
        if verified.is_empty() {
            return SleepConsolidationReport {
                episodes_folded: 0,
                before_mean_surprise: 0.0,
                after_mean_surprise: 0.0,
                cert_sealed: false,
                cert_digest: None,
            };
        }

        // Snapshot prior-cycle protected coordinates BEFORE updating curvature for this cycle
        // so sensitive prior-task directions remain frozen while brand-new tasks can learn.
        let mut protected_mask = [false; D_Z];
        let mut has_protected = false;
        if self.curvature().samples() > 0 {
            let eps = self.curvature().eps();
            let sens = self.curvature().sensitivities();
            for idx in self.curvature().top_k_indices(DEFAULT_PROTECTED_TOP_K) {
                if idx < D_Z && sens[idx] > eps {
                    protected_mask[idx] = true;
                    has_protected = true;
                }
            }
        }
        let mask_opt = if has_protected {
            Some(&protected_mask)
        } else {
            None
        };

        // Pre-sleep evaluation across verified episodes.
        let mut saw_non_finite = !lr.is_finite() || lr < 0.0;
        let mut before_sum = 0.0_f64;
        let mut finite_count = 0usize;
        let mut pre_grads: Vec<[f32; D_Z]> = Vec::with_capacity(verified.len());

        for ep in &verified {
            if !all_finite(&ep.z_t) || !all_finite(&ep.a_t) || !all_finite(&ep.z_next) {
                saw_non_finite = true;
                continue;
            }
            let z_hat = self.jepa().predict(&ep.z_t, &ep.a_t);
            let (s, grad) = l2_error_and_grad(&z_hat, &ep.z_next);
            if s.is_finite() && all_finite(&grad) {
                before_sum += s as f64;
                finite_count += 1;
                pre_grads.push(grad);
            } else {
                saw_non_finite = true;
            }
        }

        if saw_non_finite {
            let _ = self.homeostasis_mut().observe_surprise(f32::NAN);
        }

        let before_mean_surprise = if finite_count > 0 {
            (before_sum / finite_count as f64) as f32
        } else {
            0.0
        };

        // Refuse to mutate weights/engram/chain if HomeostasisGuard already tripped Rollback.
        if saw_non_finite || self.homeostasis().last_action() == HomeostasisAction::Rollback {
            return SleepConsolidationReport {
                episodes_folded: 0,
                before_mean_surprise,
                after_mean_surprise: before_mean_surprise,
                cert_sealed: false,
                cert_digest: None,
            };
        }

        let mut episodes_folded = 0usize;
        let mut folded_episodes: Vec<&SleepEpisode> = Vec::with_capacity(verified.len());

        for ep in &verified {
            if !all_finite(&ep.z_t) || !all_finite(&ep.a_t) || !all_finite(&ep.z_next) {
                continue;
            }
            let receipt =
                self.jepa_mut()
                    .predict_and_learn(&ep.z_t, &ep.a_t, &ep.z_next, lr, mask_opt);
            if !receipt.accepted {
                continue;
            }
            episodes_folded += 1;
            folded_episodes.push(*ep);

            if !ep.cue.is_empty() && !ep.winning_action.is_empty() {
                self.engram_mut().insert_fact(
                    &ep.cue,
                    &ep.winning_action,
                    ep.rejected_trap.as_deref(),
                    DEFAULT_CONTRASTIVE_ALPHA,
                );
            }
            let _ = self.continuum_mut().step_observe(
                &ep.z_t[..SKILL_M],
                &ep.z_next[..SKILL_M],
                receipt.surprise,
            );
        }

        // Update DiagonalCurvature from verified episodes' gradients for subsequent sleep cycles.
        for grad in &pre_grads {
            let _ = self.observe_curvature_grad(grad);
        }

        if episodes_folded > 0 {
            self.engram_mut().cleanup(DEFAULT_CLEANUP_ITERS);
        }

        // Post-sleep read-only surprise evaluation.
        let mut after_sum = 0.0_f64;
        let mut after_count = 0usize;
        for ep in &folded_episodes {
            let z_hat = self.jepa().predict(&ep.z_t, &ep.a_t);
            let (s, _) = l2_error_and_grad(&z_hat, &ep.z_next);
            if s.is_finite() {
                after_sum += s as f64;
                after_count += 1;
            }
        }
        let after_mean_surprise = if after_count > 0 {
            (after_sum / after_count as f64) as f32
        } else {
            before_mean_surprise
        };

        if episodes_folded == 0 {
            return SleepConsolidationReport {
                episodes_folded: 0,
                before_mean_surprise,
                after_mean_surprise,
                cert_sealed: false,
                cert_digest: None,
            };
        }

        let verdict = self.homeostasis_mut().observe_surprise(after_mean_surprise);
        if verdict.action == HomeostasisAction::Rollback {
            return SleepConsolidationReport {
                episodes_folded,
                before_mean_surprise,
                after_mean_surprise,
                cert_sealed: false,
                cert_digest: None,
            };
        }

        let jepa_snapshot = self.jepa().encode_bytes();
        let artifact_hash =
            compute_sleep_artifact_hash(epoch, episodes_folded, &jepa_snapshot, &folded_episodes);
        let score_q16 = f32_to_q16_i32((before_mean_surprise - after_mean_surprise).max(0.0));
        match self.seal_sleep_certificate(
            epoch,
            SLEEP_CERT_DOMAIN,
            artifact_hash,
            SLEEP_VERIFIED_FLAG,
            verdict.action,
            score_q16,
        ) {
            Ok(digest) => SleepConsolidationReport {
                episodes_folded,
                before_mean_surprise,
                after_mean_surprise,
                cert_sealed: true,
                cert_digest: Some(digest),
            },
            Err(_) => SleepConsolidationReport {
                episodes_folded,
                before_mean_surprise,
                after_mean_surprise,
                cert_sealed: false,
                cert_digest: None,
            },
        }
    }

    /// Retroactively corrects drifted labile trajectories through [`RetroactiveLoopRing`]
    /// BEFORE feeding them into [`Self::run_sleep_consolidation`] (`Stratum0Jepa` replay,
    /// `HolographicEngramBank`, `ContinuumMemorySystem`, and `ProofCertificate` sealing).
    ///
    /// Validates `step_variance` and every [`LoopClosureObservation`] up front so hostile inputs
    /// cannot partially mutate the ring or daemon state. Only `verified == true` episodes enter
    /// the ring or replay buffer.
    pub fn consolidate_with_loop_closure(
        &mut self,
        epoch: u64,
        episodes: &[SleepEpisode],
        lr: f32,
        step_variance: f32,
        ring: &mut RetroactiveLoopRing,
        closures: &[LoopClosureObservation],
    ) -> Result<SleepLoopClosureReport, SomaDaemonError> {
        if !(step_variance > 0.0 && step_variance.is_finite()) {
            return Err(SomaDaemonError::CraftConflict(format!(
                "sleep loop closure step_variance must be finite and > 0, got {step_variance}"
            )));
        }
        for c in closures {
            if c.at_episode >= episodes.len() {
                return Err(SomaDaemonError::CraftConflict(format!(
                    "loop closure at_episode {} out of bounds for {} episodes",
                    c.at_episode,
                    episodes.len()
                )));
            }
            let target_ep = &episodes[c.at_episode];
            if !target_ep.verified {
                return Err(SomaDaemonError::CraftConflict(format!(
                    "loop closure at_episode {} targets unverified episode",
                    c.at_episode
                )));
            }
            if !all_finite(&target_ep.z_t)
                || !all_finite(&target_ep.a_t)
                || !all_finite(&target_ep.z_next)
            {
                return Err(SomaDaemonError::CraftConflict(format!(
                    "loop closure at_episode {} targets episode with non-finite coordinates",
                    c.at_episode
                )));
            }
            if !(c.obs_variance > 0.0 && c.obs_variance.is_finite()) {
                return Err(SomaDaemonError::CraftConflict(format!(
                    "loop closure obs_variance must be finite and > 0, got {}",
                    c.obs_variance
                )));
            }
            if !all_finite(&c.observed_z) {
                return Err(SomaDaemonError::CraftConflict(String::from(
                    "loop closure observed_z contains non-finite coordinate",
                )));
            }
        }

        if self.homeostasis().last_action() == HomeostasisAction::Rollback
            || !episodes.iter().any(|e| e.verified)
        {
            let consolidation = self.run_sleep_consolidation(epoch, episodes, lr);
            return Ok(SleepLoopClosureReport {
                consolidation,
                raw_before_mean_surprise: 0.0,
                closures_applied: 0,
                last_closure: None,
            });
        }

        // Measure pre-closure surprise read-only on verified finite episodes.
        let mut raw_sum = 0.0_f64;
        let mut raw_count = 0usize;
        for ep in episodes.iter().filter(|e| e.verified) {
            if !all_finite(&ep.z_t) || !all_finite(&ep.a_t) || !all_finite(&ep.z_next) {
                continue;
            }
            let z_hat = self.jepa().predict(&ep.z_t, &ep.a_t);
            let (s, _) = l2_error_and_grad(&z_hat, &ep.z_next);
            if s.is_finite() {
                raw_sum += s as f64;
                raw_count += 1;
            }
        }
        let raw_before_mean_surprise = if raw_count > 0 {
            (raw_sum / raw_count as f64) as f32
        } else {
            0.0
        };

        // Track ring epochs for verified finite episodes so closures spanning > RETRO_RING_CAP
        // still write each window's corrected estimates back into `corrected` immediately.
        let mut corrected: Vec<SleepEpisode> = episodes.to_vec();
        let mut next_ep_ring_epoch: Vec<Option<u64>> = Vec::with_capacity(episodes.len());
        let mut prev_ep_chained: Vec<bool> = Vec::with_capacity(episodes.len());
        let mut last_verified_idx: Option<usize> = None;

        // Stage all ring pushes and loop closures on a local working copy (11,280 B) so any
        // mid-batch error leaves the caller's `ring` bit-for-bit untouched.
        let mut staged_ring = ring.clone();
        let base_epoch = staged_ring.latest().map_or(0, |e| e.epoch.saturating_add(1));
        let mut next_ring_epoch = base_epoch;
        let mut pushed_anchor = false;
        let mut closures_applied = 0usize;
        let mut last_closure: Option<LoopClosureReport> = None;

        for orig_idx in 0..episodes.len() {
            let ep = &episodes[orig_idx];
            if !ep.verified
                || !all_finite(&ep.z_t)
                || !all_finite(&ep.a_t)
                || !all_finite(&ep.z_next)
            {
                next_ep_ring_epoch.push(None);
                prev_ep_chained.push(false);
                continue;
            }

            let is_chained = last_verified_idx
                .is_some_and(|prev| approx_chained(&episodes[prev].z_next, &ep.z_t));
            if !pushed_anchor {
                staged_ring.push(
                    next_ring_epoch,
                    ep.z_t,
                    step_variance,
                    cue_anchor_hash(&ep.cue),
                )?;
                next_ring_epoch = next_ring_epoch.saturating_add(1);
                pushed_anchor = true;
            }

            let ep_ring_epoch = next_ring_epoch;
            staged_ring.push(
                ep_ring_epoch,
                ep.z_next,
                step_variance,
                cue_anchor_hash(&ep.cue),
            )?;
            next_ring_epoch = next_ring_epoch.saturating_add(1);
            next_ep_ring_epoch.push(Some(ep_ring_epoch));
            prev_ep_chained.push(is_chained);
            last_verified_idx = Some(orig_idx);

            for c in closures {
                if c.at_episode == orig_idx {
                    let report =
                        staged_ring.close_loop(c.anchor_epoch, &c.observed_z, c.obs_variance)?;
                    closures_applied += 1;
                    last_closure = Some(report);

                    // Flush corrected ring window back into the labile episode copy.
                    let mut prev_corrected_next: Option<[f32; D_Z]> = None;
                    for j in 0..=orig_idx {
                        if let Some(re) = next_ep_ring_epoch[j] {
                            if prev_ep_chained[j] {
                                if let Some(pn) = prev_corrected_next {
                                    corrected[j].z_t = pn;
                                }
                            }
                            if let Some(entry) = staged_ring.get(re) {
                                corrected[j].z_next = entry.z_est;
                                prev_corrected_next = Some(entry.z_est);
                            } else {
                                prev_corrected_next = Some(corrected[j].z_next);
                            }
                        } else {
                            prev_corrected_next = None;
                        }
                    }
                }
            }
        }

        let consolidation = self.run_sleep_consolidation(epoch, &corrected, lr);
        if consolidation.episodes_folded > 0 {
            *ring = staged_ring;
        }
        Ok(SleepLoopClosureReport {
            consolidation,
            raw_before_mean_surprise,
            closures_applied,
            last_closure,
        })
    }
}
