// SPDX-License-Identifier: GPL-3.0-only
//! Closed-loop deterministic parameter refinement over [`ForgeProgram`]
//! parameter bounds using spectral/timbral target evaluators.

use crate::analyzer::{
    analyze_timbre, match_audio, match_harmonics, match_partials, render_preview_f32,
    TimbreMetrics,
};
use crate::opcodes::{ForgeProgram, NUM_PARAMS};

/// Target objective for closed-loop [`refine_params`] optimization.
#[derive(Clone, Debug)]
pub enum RefinementTarget {
    Audio {
        reference: Vec<f32>,
        sample_rate: u32,
        midi_note: u8,
        duration_secs: f32,
    },
    Partials {
        partials_hz_amp: Vec<(f32, f32)>,
        sample_rate: u32,
        midi_note: u8,
        duration_secs: f32,
    },
    Harmonics {
        f0_hz: f32,
        harmonic_amps: Vec<f32>,
        sample_rate: u32,
        midi_note: u8,
        duration_secs: f32,
    },
    Metrics {
        target: TimbreMetrics,
        sample_rate: u32,
        midi_note: u8,
        duration_secs: f32,
    },
}

/// Summary returned by [`refine_params`].
#[derive(Clone, Debug, PartialEq)]
pub struct RefinementResult {
    pub initial_score: f32,
    pub final_score: f32,
    pub iterations: usize,
    pub optimized_params: Vec<f32>,
    pub metrics: TimbreMetrics,
}

fn target_params(target: &RefinementTarget) -> (u32, u8, f32) {
    match target {
        RefinementTarget::Audio {
            sample_rate,
            midi_note,
            duration_secs,
            ..
        }
        | RefinementTarget::Partials {
            sample_rate,
            midi_note,
            duration_secs,
            ..
        }
        | RefinementTarget::Harmonics {
            sample_rate,
            midi_note,
            duration_secs,
            ..
        }
        | RefinementTarget::Metrics {
            sample_rate,
            midi_note,
            duration_secs,
            ..
        } => (*sample_rate, *midi_note, *duration_secs),
    }
}

fn score_candidate(program: &ForgeProgram, target: &RefinementTarget) -> (f32, TimbreMetrics) {
    let (sr, note, dur) = target_params(target);
    let (left, right) = render_preview_f32(program, &[note], dur, sr);
    let mono: Vec<f32> = left
        .iter()
        .zip(right.iter())
        .map(|(&l, &r)| 0.5 * (l + r))
        .collect();
    let metrics = analyze_timbre(&mono, sr);

    let score = match target {
        RefinementTarget::Audio { reference, .. } => match_audio(&mono, reference, sr).similarity,
        RefinementTarget::Partials {
            partials_hz_amp, ..
        } => match_partials(&mono, partials_hz_amp, sr).score,
        RefinementTarget::Harmonics {
            f0_hz,
            harmonic_amps,
            ..
        } => match_harmonics(&mono, *f0_hz, harmonic_amps, sr).score,
        RefinementTarget::Metrics { target: want, .. } => {
            let cent_err = (metrics.spectral_centroid_hz - want.spectral_centroid_hz).abs()
                / want.spectral_centroid_hz.max(200.0);
            let harm_err = (metrics.harmonicity_ratio - want.harmonicity_ratio).abs();
            let flat_err = (metrics.spectral_flatness - want.spectral_flatness).abs();
            let oe_err = ((metrics.odd_even_harmonic_ratio + 1.0).ln()
                - (want.odd_even_harmonic_ratio + 1.0).ln())
            .abs();
            (0.45 * (-cent_err).exp()
                + 0.25 * (-2.0 * harm_err).exp()
                + 0.15 * (-2.0 * flat_err).exp()
                + 0.15 * (-oe_err).exp())
            .clamp(0.0, 1.0)
        }
    };

    (score, metrics)
}

/// Performs deterministic coordinate-pattern search over `program.param_meta`
/// bounds to maximize match score against `target`.
pub fn refine_params(
    program: &mut ForgeProgram,
    target: &RefinementTarget,
    max_iters: usize,
) -> RefinementResult {
    let param_count = program.param_meta.len().min(NUM_PARAMS);
    let mut best_norms: Vec<f32> = program
        .param_meta
        .iter()
        .take(param_count)
        .map(|s| s.normalize(s.default))
        .collect();

    let (initial_score, mut best_metrics) = score_candidate(program, target);
    let mut best_score = initial_score;
    let mut iterations = 0usize;

    if param_count == 0 || max_iters == 0 {
        return RefinementResult {
            initial_score,
            final_score: best_score,
            iterations,
            optimized_params: program.param_meta.iter().map(|s| s.default).collect(),
            metrics: best_metrics,
        };
    }

    let mut step = 0.25_f32;
    while iterations < max_iters && step >= 0.02 {
        let mut improved_in_sweep = false;
        for p in 0..param_count {
            if iterations >= max_iters {
                break;
            }
            let orig_norm = best_norms[p];
            let orig_default = program.param_meta[p].default;

            for dir in [1.0_f32, -1.0_f32] {
                if iterations >= max_iters {
                    break;
                }
                let cand_norm = (orig_norm + dir * step).clamp(0.0, 1.0);
                if (cand_norm - orig_norm).abs() < 1.0e-5 {
                    continue;
                }
                program.param_meta[p].default = program.param_meta[p].denormalize(cand_norm);
                let (cand_score, cand_metrics) = score_candidate(program, target);
                iterations += 1;

                if cand_score > best_score + 1.0e-5 {
                    best_score = cand_score;
                    best_norms[p] = cand_norm;
                    best_metrics = cand_metrics;
                    improved_in_sweep = true;
                    break;
                } else {
                    program.param_meta[p].default = orig_default;
                }
            }
        }
        if !improved_in_sweep {
            step *= 0.5;
        }
    }

    // Ensure final param defaults match best_norms
    for (p, &norm) in best_norms.iter().enumerate() {
        program.param_meta[p].default = program.param_meta[p].denormalize(norm);
    }

    RefinementResult {
        initial_score,
        final_score: best_score,
        iterations,
        optimized_params: program.param_meta.iter().map(|s| s.default).collect(),
        metrics: best_metrics,
    }
}
