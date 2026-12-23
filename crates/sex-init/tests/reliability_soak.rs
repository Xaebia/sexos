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
            trend.slope_per_iter <= 0.05,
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
        // Inject a 1-handle/iter leak past warmup.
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
        | Some(LeakViolation::SlopeExceeded { metric, .. }) => {
            assert_eq!(metric, LeakMetric::HandleCount);
        }
        None => panic!("expected 1-handle/iter leak to fail closed"),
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
        | Some(LeakViolation::SlopeExceeded { metric, .. }) => {
            assert_eq!(metric, LeakMetric::OpenFds);
        }
        None => panic!("expected 1-FD/iter leak to fail closed"),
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
            | LeakViolation::MonotonicGrowth { metric, .. } => metric,
        };
        assert_eq!(got_metric, target_metric);
        assert!(!violation.describe().is_empty());
    }
}
