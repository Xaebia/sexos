// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Strict zero-growth leak gate and 168-hour soak analyzer for SexOS (`#1557` P5).
//!
//! Samples five resource dimensions per iteration:
//! 1. `pd_mem_pages`     — total PD memory pages (`SYS_STATS` domain walk)
//! 2. `kernel_heap_kib`  — kernel heap bytes in KiB (`OP_KERNEL`)
//! 3. `handle_count`     — kernel/service capability handles (`OP_ORGAN`)
//! 4. `open_fds`         — live open file descriptors in `sexfiles` (`OP_OPEN_FD_COUNT`)
//! 5. `slab_pool_blocks` — live kernel heap/slab & pool blocks
//!
//! Fails closed past warmup on ANY of:
//! - Residual drift above warmup baseline (`value - warmup_max > max_residual`)
//! - Positive OLS linear slope (`slope_per_iter > max_slope_per_iter && r2 >= min_r2`)
//! - Monotonic non-decreasing growth run across `monotonic_window` iterations
//!   with positive net rise (catching even a 1-handle/iter or 1-FD/iter leak).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// Resource dimensions monitored by the P5 zero-growth leak gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeakMetric {
    PdMemPages,
    KernelHeapKib,
    HandleCount,
    OpenFds,
    SlabPoolBlocks,
}

impl LeakMetric {
    pub const ALL: [LeakMetric; 5] = [
        LeakMetric::PdMemPages,
        LeakMetric::KernelHeapKib,
        LeakMetric::HandleCount,
        LeakMetric::OpenFds,
        LeakMetric::SlabPoolBlocks,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            LeakMetric::PdMemPages => "pd_mem_pages",
            LeakMetric::KernelHeapKib => "kernel_heap_kib",
            LeakMetric::HandleCount => "handle_count",
            LeakMetric::OpenFds => "open_fds",
            LeakMetric::SlabPoolBlocks => "slab_pool_blocks",
        }
    }
}

/// One iteration's telemetry sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeakSample {
    pub iter: u64,
    pub virtual_secs: u64,
    pub pd_mem_pages: u64,
    pub kernel_heap_kib: u64,
    pub handle_count: u64,
    pub open_fds: u64,
    pub slab_pool_blocks: u64,
}

impl LeakSample {
    pub const fn metric(self, m: LeakMetric) -> u64 {
        match m {
            LeakMetric::PdMemPages => self.pd_mem_pages,
            LeakMetric::KernelHeapKib => self.kernel_heap_kib,
            LeakMetric::HandleCount => self.handle_count,
            LeakMetric::OpenFds => self.open_fds,
            LeakMetric::SlabPoolBlocks => self.slab_pool_blocks,
        }
    }
}

/// Strict fail-closed thresholds for post-warmup resource stability.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeakThresholds {
    pub warmup_iters: usize,
    pub max_residual_pd_pages: u64,
    pub max_residual_heap_kib: u64,
    pub max_residual_handles: u64,
    pub max_residual_open_fds: u64,
    pub max_residual_slab_blocks: u64,
    pub min_slope_samples: usize,
    pub max_slope_per_iter: f64,
    pub min_r2_for_slope: f64,
    pub monotonic_window: usize,
    pub min_monotonic_rise: u64,
}

impl Default for LeakThresholds {
    fn default() -> Self {
        Self {
            warmup_iters: 4,
            max_residual_pd_pages: 128,
            max_residual_heap_kib: 512,
            max_residual_handles: 8,
            max_residual_open_fds: 4,
            max_residual_slab_blocks: 64,
            min_slope_samples: 6,
            max_slope_per_iter: 0.25,
            min_r2_for_slope: 0.70,
            monotonic_window: 6,
            min_monotonic_rise: 4,
        }
    }
}

impl LeakThresholds {
    pub const fn max_residual(self, m: LeakMetric) -> u64 {
        match m {
            LeakMetric::PdMemPages => self.max_residual_pd_pages,
            LeakMetric::KernelHeapKib => self.max_residual_heap_kib,
            LeakMetric::HandleCount => self.max_residual_handles,
            LeakMetric::OpenFds => self.max_residual_open_fds,
            LeakMetric::SlabPoolBlocks => self.max_residual_slab_blocks,
        }
    }
}

/// Why the leak gate failed closed.
#[derive(Clone, Debug, PartialEq)]
pub enum LeakViolation {
    ResidualExceeded {
        metric: LeakMetric,
        iter: u64,
        baseline_max: u64,
        observed: u64,
        delta: u64,
        limit: u64,
    },
    SlopeExceeded {
        metric: LeakMetric,
        iter: u64,
        slope_per_iter: f64,
        r_squared: f64,
        limit: f64,
    },
    MonotonicGrowth {
        metric: LeakMetric,
        iter: u64,
        window: usize,
        net_rise: u64,
    },
}

impl LeakViolation {
    pub fn describe(&self) -> String {
        match self {
            LeakViolation::ResidualExceeded {
                metric,
                iter,
                baseline_max,
                observed,
                delta,
                limit,
            } => format!(
                "iter {}: {} residual {} exceeds limit {} (observed={} baseline_max={})",
                iter,
                metric.name(),
                delta,
                limit,
                observed,
                baseline_max
            ),
            LeakViolation::SlopeExceeded {
                metric,
                iter,
                slope_per_iter,
                r_squared,
                limit,
            } => format!(
                "iter {}: {} OLS slope {:.4}/iter (R2={:.3}) exceeds limit {:.4}/iter",
                iter,
                metric.name(),
                slope_per_iter,
                r_squared,
                limit
            ),
            LeakViolation::MonotonicGrowth {
                metric,
                iter,
                window,
                net_rise,
            } => format!(
                "iter {}: {} grew monotonically by +{} across {} consecutive samples",
                iter,
                metric.name(),
                net_rise,
                window
            ),
        }
    }
}

/// Per-metric OLS regression and residual summary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetricTrend {
    pub metric: LeakMetric,
    pub baseline_max: u64,
    pub final_value: u64,
    pub max_residual: u64,
    pub slope_per_iter: f64,
    pub slope_per_hour: f64,
    pub r_squared: f64,
}

/// Overall summary of a soak run.
#[derive(Clone, Debug, PartialEq)]
pub struct LeakReport {
    pub samples: usize,
    pub virtual_hours: f64,
    pub passed: bool,
    pub violation: Option<LeakViolation>,
    pub trends: Vec<MetricTrend>,
}

/// Stateful fail-closed zero-growth leak gate.
#[derive(Clone, Debug)]
pub struct LeakGate {
    pub thresholds: LeakThresholds,
    samples: Vec<LeakSample>,
    baselines: [Option<u64>; 5],
}

impl LeakGate {
    pub fn new(thresholds: LeakThresholds) -> Self {
        Self {
            thresholds,
            samples: Vec::new(),
            baselines: [None; 5],
        }
    }

    pub fn samples(&self) -> &[LeakSample] {
        &self.samples
    }

    /// Record one sample and fail closed immediately if any threshold is breached.
    pub fn record(&mut self, sample: LeakSample) -> Result<(), LeakViolation> {
        let idx = self.samples.len();
        self.samples.push(sample);

        if idx < self.thresholds.warmup_iters {
            for (mi, &m) in LeakMetric::ALL.iter().enumerate() {
                let val = sample.metric(m);
                self.baselines[mi] = Some(self.baselines[mi].map_or(val, |b| b.max(val)));
            }
            return Ok(());
        }

        // First post-warmup sample establishes baseline if warmup_iters == 0.
        for (mi, &m) in LeakMetric::ALL.iter().enumerate() {
            if self.baselines[mi].is_none() {
                self.baselines[mi] = Some(sample.metric(m));
            }
        }

        let post = &self.samples[self.thresholds.warmup_iters..];
        for (mi, &m) in LeakMetric::ALL.iter().enumerate() {
            let val = sample.metric(m);
            let base = self.baselines[mi].unwrap_or(val);
            let delta = val.saturating_sub(base);
            let limit = self.thresholds.max_residual(m);
            if delta > limit {
                return Err(LeakViolation::ResidualExceeded {
                    metric: m,
                    iter: sample.iter,
                    baseline_max: base,
                    observed: val,
                    delta,
                    limit,
                });
            }

            if post.len() >= self.thresholds.monotonic_window && self.thresholds.monotonic_window >= 2
            {
                let tail = &post[post.len() - self.thresholds.monotonic_window..];
                let non_decreasing = tail.windows(2).all(|w| w[1].metric(m) >= w[0].metric(m));
                let rise = tail.last().unwrap().metric(m).saturating_sub(tail[0].metric(m));
                if non_decreasing && rise >= self.thresholds.min_monotonic_rise {
                    return Err(LeakViolation::MonotonicGrowth {
                        metric: m,
                        iter: sample.iter,
                        window: self.thresholds.monotonic_window,
                        net_rise: rise,
                    });
                }
            }

            if post.len() >= self.thresholds.min_slope_samples {
                let trend = compute_trend(m, base, post);
                if trend.slope_per_iter > self.thresholds.max_slope_per_iter
                    && trend.r_squared >= self.thresholds.min_r2_for_slope
                {
                    return Err(LeakViolation::SlopeExceeded {
                        metric: m,
                        iter: sample.iter,
                        slope_per_iter: trend.slope_per_iter,
                        r_squared: trend.r_squared,
                        limit: self.thresholds.max_slope_per_iter,
                    });
                }
            }
        }

        Ok(())
    }

    /// Evaluate the entire collected series and produce a structured report.
    pub fn evaluate_series(thresholds: LeakThresholds, series: &[LeakSample]) -> LeakReport {
        let mut gate = Self::new(thresholds);
        let mut violation = None;
        for &s in series {
            if let Err(v) = gate.record(s) {
                violation = Some(v);
                break;
            }
        }

        let post = if gate.samples.len() > thresholds.warmup_iters {
            &gate.samples[thresholds.warmup_iters..]
        } else {
            &gate.samples[..]
        };

        let mut trends = Vec::with_capacity(LeakMetric::ALL.len());
        for (mi, &m) in LeakMetric::ALL.iter().enumerate() {
            let base = gate.baselines[mi].unwrap_or(0);
            trends.push(compute_trend(m, base, post));
        }

        let virtual_hours = if let (Some(first), Some(last)) = (series.first(), series.last()) {
            last.virtual_secs.saturating_sub(first.virtual_secs) as f64 / 3600.0
        } else {
            0.0
        };

        LeakReport {
            samples: gate.samples.len(),
            virtual_hours,
            passed: violation.is_none() && !series.is_empty(),
            violation,
            trends,
        }
    }
}

fn compute_trend(metric: LeakMetric, baseline_max: u64, post: &[LeakSample]) -> MetricTrend {
    if post.is_empty() {
        return MetricTrend {
            metric,
            baseline_max,
            final_value: baseline_max,
            max_residual: 0,
            slope_per_iter: 0.0,
            slope_per_hour: 0.0,
            r_squared: 0.0,
        };
    }

    let n = post.len() as f64;
    let mut sum_x = 0.0;
    let mut sum_t = 0.0;
    let mut sum_y = 0.0;
    let mut max_res = 0u64;

    for (i, s) in post.iter().enumerate() {
        let y = s.metric(metric);
        max_res = max_res.max(y.saturating_sub(baseline_max));
        sum_x += i as f64;
        sum_t += s.virtual_secs as f64 / 3600.0;
        sum_y += y as f64;
    }

    let final_value = post.last().unwrap().metric(metric);
    if post.len() < 2 {
        return MetricTrend {
            metric,
            baseline_max,
            final_value,
            max_residual: max_res,
            slope_per_iter: 0.0,
            slope_per_hour: 0.0,
            r_squared: 0.0,
        };
    }

    let mean_x = sum_x / n;
    let mean_t = sum_t / n;
    let mean_y = sum_y / n;

    let mut var_x = 0.0;
    let mut var_t = 0.0;
    let mut var_y = 0.0;
    let mut cov_xy = 0.0;
    let mut cov_ty = 0.0;

    for (i, s) in post.iter().enumerate() {
        let dx = i as f64 - mean_x;
        let dt = (s.virtual_secs as f64 / 3600.0) - mean_t;
        let dy = s.metric(metric) as f64 - mean_y;
        var_x += dx * dx;
        var_t += dt * dt;
        var_y += dy * dy;
        cov_xy += dx * dy;
        cov_ty += dt * dy;
    }

    let slope_per_iter = if var_x > 0.0 { cov_xy / var_x } else { 0.0 };
    let slope_per_hour = if var_t > 0.0 { cov_ty / var_t } else { 0.0 };
    let r_squared = if var_x > 0.0 && var_y > 0.0 {
        (cov_xy * cov_xy) / (var_x * var_y)
    } else {
        0.0
    };

    MetricTrend {
        metric,
        baseline_max,
        final_value,
        max_residual: max_res,
        slope_per_iter,
        slope_per_hour,
        r_squared,
    }
}
