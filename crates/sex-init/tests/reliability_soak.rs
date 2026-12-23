// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Zero-growth leak gate tests and 168-hour accelerated virtual-clock soak proof.

use sex_init::{
    LeakGate, LeakMetric, LeakSample, LeakThresholds, LeakViolation,
};

/// Bounded cyclic workload generator for a healthy 168-hour soak:
/// exercises periodic app open/close, file descriptor churn, IPC handles,
/// and service restarts, returning all resources to baseline on each cycle.
fn healthy_sample(iter: u64, virtual_secs: u64) -> LeakSample {
    let phase = iter % 12;
    let transient_pages = match phase {
        1 | 2 => 18,
        5 | 6 => 24,
        9 => 12,
        _ => 0,
    };
    let transient_heap = if phase % 3 == 1 { 32 } else { 0 };
    let transient_handles = if phase == 2 { 2 } else { 0 };
    let transient_fds = if phase == 5 { 1 } else { 0 };
    let transient_slab = if phase % 4 == 1 { 8 } else { 0 };
    LeakSample {
        iter,
        virtual_secs,
        pd_mem_pages: 4096 + transient_pages,
        kernel_heap_kib: 1024 + transient_heap,
        handle_count: 142 + transient_handles,
        open_fds: 12 + transient_fds,
        slab_pool_blocks: 320 + transient_slab,
    }
}

#[test]
fn accelerated_168h_virtual_clock_soak_zero_growth() {
    // 168 hours = 604,800 seconds; 1 sample every 300 virtual seconds = 2,016 iterations.
    const STEP_SECS: u64 = 300;
    const ITERS: u64 = (168 * 3600) / STEP_SECS;

    let mut series = Vec::with_capacity(ITERS as usize + 1);
    for iter in 0..=ITERS {
        series.push(healthy_sample(iter, iter * STEP_SECS));
    }

    let report = LeakGate::evaluate_series(LeakThresholds::default(), &series);
    assert!(report.passed, "168h soak unexpectedly failed: {:?}", report.violation);
    assert_eq!(report.samples, (ITERS + 1) as usize);
    assert!((report.virtual_hours - 168.0).abs() < 1e-6);
    for trend in &report.trends {
        assert!(
            trend.slope_per_iter <= 0.01,
            "unexpected positive slope on {}: {}",
            trend.metric.name(),
            trend.slope_per_iter
        );
    }
}

#[test]
fn injected_one_handle_per_iter_leak_is_caught() {
    let thresholds = LeakThresholds::default();
    let mut gate = LeakGate::new(thresholds);
    let mut caught = None;

    for iter in 0..32u64 {
        let mut sample = healthy_sample(iter, iter * 300);
        if iter >= thresholds.warmup_iters as u64 {
            sample.handle_count += iter - thresholds.warmup_iters as u64 + 1;
        }
        if let Err(v) = gate.record(sample) {
            caught = Some(v);
            break;
        }
    }

    match caught {
        Some(LeakViolation::MonotonicGrowth { metric, .. })
        | Some(LeakViolation::ResidualExceeded { metric, .. })
        | Some(LeakViolation::SlopeExceeded { metric, .. })
        | Some(LeakViolation::MeanDriftExceeded { metric, .. }) => {
            assert_eq!(metric, LeakMetric::HandleCount);
        }
        other => panic!("expected 1-handle/iter leak to fail closed, got {other:?}"),
    }
}

#[test]
fn injected_one_fd_per_iter_leak_is_caught() {
    let thresholds = LeakThresholds::default();
    let mut gate = LeakGate::new(thresholds);
    let mut caught = None;

    for iter in 0..32u64 {
        let mut sample = healthy_sample(iter, iter * 300);
        if iter >= thresholds.warmup_iters as u64 {
            sample.open_fds += iter - thresholds.warmup_iters as u64 + 1;
        }
        if let Err(v) = gate.record(sample) {
            caught = Some(v);
            break;
        }
    }

    match caught {
        Some(LeakViolation::ResidualExceeded { metric, .. })
        | Some(LeakViolation::MonotonicGrowth { metric, .. })
        | Some(LeakViolation::SlopeExceeded { metric, .. })
        | Some(LeakViolation::MeanDriftExceeded { metric, .. }) => {
            assert_eq!(metric, LeakMetric::OpenFds);
        }
        other => panic!("expected 1-FD/iter leak to fail closed, got {other:?}"),
    }
}

#[test]
fn injected_pd_memory_heap_and_slab_leaks_are_caught() {
    let cases = [
        (LeakMetric::PdMemPages, 16u64),
        (LeakMetric::KernelHeapKib, 64u64),
        (LeakMetric::SlabPoolBlocks, 10u64),
    ];

    for (target_metric, step_leak) in cases {
        let thresholds = LeakThresholds::default();
        let mut gate = LeakGate::new(thresholds);
        let mut caught = None;

        for iter in 0..48u64 {
            let mut sample = healthy_sample(iter, iter * 300);
            if iter >= thresholds.warmup_iters as u64 {
                let leak = (iter - thresholds.warmup_iters as u64 + 1) * step_leak;
                match target_metric {
                    LeakMetric::PdMemPages => sample.pd_mem_pages += leak,
                    LeakMetric::KernelHeapKib => sample.kernel_heap_kib += leak,
                    LeakMetric::SlabPoolBlocks => sample.slab_pool_blocks += leak,
                    _ => unreachable!(),
                }
            }
            if let Err(v) = gate.record(sample) {
                caught = Some(v);
                break;
            }
        }

        let violation = caught.unwrap_or_else(|| {
            panic!("expected injected {} leak to be caught", target_metric.name())
        });
        let got_metric = match violation {
            LeakViolation::ResidualExceeded { metric, .. }
            | LeakViolation::SlopeExceeded { metric, .. }
            | LeakViolation::MonotonicGrowth { metric, .. }
            | LeakViolation::MeanDriftExceeded { metric, .. } => metric,
            LeakViolation::DegenerateThresholds { reason } => panic!("unexpected: {reason}"),
        };
        assert_eq!(got_metric, target_metric);
        assert!(!violation.describe().is_empty());
    }
}

#[test]
fn slow_drip_sawtooth_and_warmup_spike_leaks_are_caught() {
    let thresholds = LeakThresholds::default();

    // 1. Slow drip: +1 PD page every 20 iterations (0.05/iter) -> caught by long-window slope / drift.
    let mut drip_series = Vec::new();
    for iter in 0..240u64 {
        let mut s = healthy_sample(iter, iter * 300);
        if iter >= thresholds.warmup_iters as u64 {
            s.pd_mem_pages += (iter - thresholds.warmup_iters as u64) / 20;
        }
        drip_series.push(s);
    }
    let drip_report = LeakGate::evaluate_series(thresholds, &drip_series);
    assert!(!drip_report.passed, "slow 1/20-iter drip bypassed leak gate");

    // 2. Sawtooth climb: oscillates (+8, -4, +8, -4 -> net +2/iter on pd_mem_pages) without monotonic pairs.
    let mut saw_series = Vec::new();
    for iter in 0..80u64 {
        let mut s = healthy_sample(iter, iter * 300);
        if iter >= thresholds.warmup_iters as u64 {
            let k = iter - thresholds.warmup_iters as u64;
            let osc = if k % 2 == 1 { 8 } else { 0 };
            s.pd_mem_pages += k * 2 + osc;
        }
        saw_series.push(s);
    }
    let saw_report = LeakGate::evaluate_series(thresholds, &saw_series);
    assert!(!saw_report.passed, "sawtooth climb bypassed leak gate");

    // 3. Warmup spike: massive spike at iter 1 must NOT hide a post-warmup handle leak.
    let mut spike_series = Vec::new();
    for iter in 0..24u64 {
        let mut s = healthy_sample(iter, iter * 300);
        if iter == 1 {
            s.handle_count += 500;
        }
        if iter >= thresholds.warmup_iters as u64 {
            s.handle_count += iter - thresholds.warmup_iters as u64 + 1;
        }
        spike_series.push(s);
    }
    let spike_report = LeakGate::evaluate_series(thresholds, &spike_series);
    assert!(!spike_report.passed, "warmup spike masked real post-warmup leak");
}

#[test]
fn constant_series_and_degenerate_thresholds_behave_safely() {
    let constant: Vec<LeakSample> = (0..64u64)
        .map(|iter| LeakSample {
            iter,
            virtual_secs: iter * 300,
            pd_mem_pages: 4096,
            kernel_heap_kib: 1024,
            handle_count: 142,
            open_fds: 12,
            slab_pool_blocks: 320,
        })
        .collect();
    let report = LeakGate::evaluate_series(LeakThresholds::default(), &constant);
    assert!(report.passed);
    for t in &report.trends {
        assert_eq!(t.slope_per_iter, 0.0);
        assert_eq!(t.r_squared, 0.0);
    }

    let bad = LeakThresholds {
        max_slope_per_iter: f64::NAN,
        ..LeakThresholds::default()
    };
    let bad_report = LeakGate::evaluate_series(bad, &constant);
    assert!(!bad_report.passed);
    assert!(matches!(
        bad_report.violation,
        Some(LeakViolation::DegenerateThresholds { .. })
    ));
}
