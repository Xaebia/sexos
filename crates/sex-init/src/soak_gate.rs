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
//! - Invalid / non-finite thresholds (`DegenerateThresholds`)
//! - Residual drift above settled post-warmup median baseline
//! - Medium-window or long-window positive OLS linear slope (`<= 0.01/iter` over `>= 48` samples)
//! - Monotonic non-decreasing growth run across `monotonic_window` iterations
//! - Sustained tail-mean drift above settled post-warmup baseline (catches sawtooth climbs)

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
    pub settled_window: usize,
    pub max_residual_pd_pages: u64,
    pub max_residual_heap_kib: u64,
    pub max_residual_handles: u64,
    pub max_residual_open_fds: u64,
    pub max_residual_slab_blocks: u64,
    pub min_slope_samples: usize,
    pub max_slope_per_iter: f64,
    pub long_slope_samples: usize,
    pub max_long_slope_per_iter: f64,
    pub noisy_drip_samples: usize,
    pub min_r2_for_slope: f64,
    pub min_r2_for_noisy_drip: f64,
    pub monotonic_window: usize,
    pub min_monotonic_rise_pd_pages: u64,
    pub min_monotonic_rise_heap_kib: u64,
    pub min_monotonic_rise_handles: u64,
    pub min_monotonic_rise_open_fds: u64,
    pub min_monotonic_rise_slab_blocks: u64,
    pub tail_mean_window: usize,
}

impl Default for LeakThresholds {
    fn default() -> Self {
        Self {
            warmup_iters: 4,
            settled_window: 3,
            max_residual_pd_pages: 128,
            max_residual_heap_kib: 512,
            max_residual_handles: 8,
            max_residual_open_fds: 4,
            max_residual_slab_blocks: 64,
            min_slope_samples: 6,
            max_slope_per_iter: 0.25,
            long_slope_samples: 48,
            max_long_slope_per_iter: 0.01,
            noisy_drip_samples: 120,
            min_r2_for_slope: 0.70,
            min_r2_for_noisy_drip: 0.05,
            monotonic_window: 6,
            min_monotonic_rise_pd_pages: 24,
            min_monotonic_rise_heap_kib: 64,
            min_monotonic_rise_handles: 4,
            min_monotonic_rise_open_fds: 4,
            min_monotonic_rise_slab_blocks: 16,
            tail_mean_window: 12,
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

    pub const fn min_monotonic_rise(self, m: LeakMetric) -> u64 {
        match m {
            LeakMetric::PdMemPages => self.min_monotonic_rise_pd_pages,
            LeakMetric::KernelHeapKib => self.min_monotonic_rise_heap_kib,
            LeakMetric::HandleCount => self.min_monotonic_rise_handles,
            LeakMetric::OpenFds => self.min_monotonic_rise_open_fds,
            LeakMetric::SlabPoolBlocks => self.min_monotonic_rise_slab_blocks,
        }
    }

    /// Validates that thresholds cannot silently disable checks via NaN/0/negatives.
    pub fn validate(self) -> Result<(), &'static str> {
        if self.settled_window == 0 {
            return Err("settled_window must be >= 1");
        }
        if self.min_slope_samples < 2
            || self.long_slope_samples < self.min_slope_samples
            || self.noisy_drip_samples < self.long_slope_samples
        {
            return Err("slope sample windows must satisfy 2 <= min_slope_samples <= long_slope_samples <= noisy_drip_samples");
        }
        if self.monotonic_window < 2 || self.tail_mean_window < 2 {
            return Err("monotonic_window and tail_mean_window must be >= 2");
        }
        if !self.max_slope_per_iter.is_finite()
            || !self.max_long_slope_per_iter.is_finite()
            || !self.min_r2_for_slope.is_finite()
            || !self.min_r2_for_noisy_drip.is_finite()
        {
            return Err("slope/R2 thresholds must be finite");
        }
        if self.max_slope_per_iter < 0.0
            || self.max_long_slope_per_iter < 0.0
            || !(0.0..=1.0).contains(&self.min_r2_for_slope)
            || !(0.0..=1.0).contains(&self.min_r2_for_noisy_drip)
        {
            return Err("slope thresholds must be >= 0 and R2 thresholds in [0, 1]");
        }
        Ok(())
    }
}

/// Why the leak gate failed closed.
#[derive(Clone, Debug, PartialEq)]
pub enum LeakViolation {
    DegenerateThresholds {
        reason: &'static str,
    },
    ResidualExceeded {
        metric: LeakMetric,
        iter: u64,
        baseline: u64,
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
    MeanDriftExceeded {
        metric: LeakMetric,
        iter: u64,
        baseline: u64,
        tail_mean: f64,
        limit: f64,
    },
}

impl LeakViolation {
    pub fn describe(&self) -> String {
        match self {
            LeakViolation::DegenerateThresholds { reason } => {
                format!("degenerate thresholds: {}", reason)
            }
            LeakViolation::ResidualExceeded {
                metric,
                iter,
                baseline,
                observed,
                delta,
                limit,
            } => format!(
                "iter {}: {} residual {} exceeds limit {} (observed={} baseline={})",
                iter,
                metric.name(),
                delta,
                limit,
                observed,
                baseline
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
            LeakViolation::MeanDriftExceeded {
                metric,
                iter,
                baseline,
                tail_mean,
                limit,
            } => format!(
                "iter {}: {} tail mean {:.2} drifted above baseline {} (limit {:.2})",
                iter,
                metric.name(),
                tail_mean,
                baseline,
                limit
            ),
        }
    }
}

/// Per-metric OLS regression and residual summary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetricTrend {
    pub metric: LeakMetric,
    pub baseline: u64,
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
    warmup_medians: [Option<u64>; 5],
    settled_baselines: [Option<u64>; 5],
}

impl LeakGate {
    pub fn new(thresholds: LeakThresholds) -> Self {
        Self {
            thresholds,
            samples: Vec::new(),
            warmup_medians: [None; 5],
            settled_baselines: [None; 5],
        }
    }

    pub fn samples(&self) -> &[LeakSample] {
        &self.samples
    }

    fn effective_baseline(&self, mi: usize, m: LeakMetric) -> u64 {
        let _ = m;
        match (self.settled_baselines[mi], self.warmup_medians[mi]) {
            (Some(s), Some(w)) => s.min(w),
            (Some(s), None) => s,
            (None, Some(w)) => w,
            (None, None) => 0,
        }
    }

    /// Record one sample and fail closed immediately if any threshold is breached.
    pub fn record(&mut self, sample: LeakSample) -> Result<(), LeakViolation> {
        if let Err(reason) = self.thresholds.validate() {
            return Err(LeakViolation::DegenerateThresholds { reason });
        }

        let idx = self.samples.len();
        self.samples.push(sample);

        if idx < self.thresholds.warmup_iters {
            if idx + 1 == self.thresholds.warmup_iters {
                let warm = &self.samples[..self.thresholds.warmup_iters];
                for (mi, &m) in LeakMetric::ALL.iter().enumerate() {
                    self.warmup_medians[mi] = Some(median_metric(warm, m));
                }
            }
            return Ok(());
        }

        let post = &self.samples[self.thresholds.warmup_iters..];
        if post.len() == self.thresholds.settled_window {
            let settled = &post[..self.thresholds.settled_window];
            for (mi, &m) in LeakMetric::ALL.iter().enumerate() {
                self.settled_baselines[mi] = Some(median_metric(settled, m));
            }
        } else if self.warmup_medians[0].is_none() && self.settled_baselines[0].is_none() {
            // warmup_iters == 0: seed initial anchor from sample 0 until settled_window fills.
            for (mi, &m) in LeakMetric::ALL.iter().enumerate() {
                self.warmup_medians[mi] = Some(sample.metric(m));
            }
        }

        for (mi, &m) in LeakMetric::ALL.iter().enumerate() {
            let val = sample.metric(m);
            let base = self.effective_baseline(mi, m);
            let delta = val.saturating_sub(base);
            let limit = self.thresholds.max_residual(m);
            if delta > limit {
                return Err(LeakViolation::ResidualExceeded {
                    metric: m,
                    iter: sample.iter,
                    baseline: base,
                    observed: val,
                    delta,
                    limit,
                });
            }

            let win = self.thresholds.monotonic_window;
            if post.len() >= win {
                let tail = &post[post.len() - win..];
                let non_decreasing = tail.windows(2).all(|w| w[1].metric(m) >= w[0].metric(m));
                let rise = tail.last().unwrap().metric(m).saturating_sub(tail[0].metric(m));
                if non_decreasing && rise >= self.thresholds.min_monotonic_rise(m) {
                    return Err(LeakViolation::MonotonicGrowth {
                        metric: m,
                        iter: sample.iter,
                        window: win,
                        net_rise: rise,
                    });
                }
            }

            let tail_win = self.thresholds.tail_mean_window;
            if post.len() >= tail_win + self.thresholds.settled_window {
                let tail = &post[post.len() - tail_win..];
                let tail_mean = tail.iter().map(|s| s.metric(m) as f64).sum::<f64>() / tail_win as f64;
                let drift_limit = (limit as f64) * 0.5;
                if tail_mean - (base as f64) > drift_limit {
                    return Err(LeakViolation::MeanDriftExceeded {
                        metric: m,
                        iter: sample.iter,
                        baseline: base,
                        tail_mean,
                        limit: drift_limit,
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
                if post.len() >= self.thresholds.long_slope_samples
                    && trend.slope_per_iter > self.thresholds.max_long_slope_per_iter
                    && (trend.r_squared >= self.thresholds.min_r2_for_slope
                        || (post.len() >= self.thresholds.noisy_drip_samples
                            && trend.r_squared >= self.thresholds.min_r2_for_noisy_drip))
                {
                    return Err(LeakViolation::SlopeExceeded {
                        metric: m,
                        iter: sample.iter,
                        slope_per_iter: trend.slope_per_iter,
                        r_squared: trend.r_squared,
                        limit: self.thresholds.max_long_slope_per_iter,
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
            let base = gate.effective_baseline(mi, m);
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

fn median_metric(samples: &[LeakSample], m: LeakMetric) -> u64 {
    let mut vals: Vec<u64> = samples.iter().map(|s| s.metric(m)).collect();
    vals.sort_unstable();
    vals[vals.len() / 2]
}

fn compute_trend(metric: LeakMetric, baseline: u64, post: &[LeakSample]) -> MetricTrend {
    if post.is_empty() {
        return MetricTrend {
            metric,
            baseline,
            final_value: baseline,
            max_residual: 0,
            slope_per_iter: 0.0,
            slope_per_hour: 0.0,
            r_squared: 0.0,
        };
    }

    let mut max_res = 0u64;
    let mut n = 0.0f64;
    let mut mean_x = 0.0f64;
    let mut mean_t = 0.0f64;
    let mut mean_y = 0.0f64;
    let mut m2_x = 0.0f64;
    let mut m2_t = 0.0f64;
    let mut m2_y = 0.0f64;
    let mut c_xy = 0.0f64;
    let mut c_ty = 0.0f64;

    for (i, s) in post.iter().enumerate() {
        let y_u64 = s.metric(metric);
        max_res = max_res.max(y_u64.saturating_sub(baseline));
        let x = i as f64;
        let t = s.virtual_secs as f64 / 3600.0;
        let y = y_u64 as f64;
        n += 1.0;
        let dx = x - mean_x;
        let dt = t - mean_t;
        let dy = y - mean_y;
        mean_x += dx / n;
        mean_t += dt / n;
        mean_y += dy / n;
        let dx2 = x - mean_x;
        let dt2 = t - mean_t;
        let dy2 = y - mean_y;
        m2_x += dx * dx2;
        m2_t += dt * dt2;
        m2_y += dy * dy2;
        c_xy += dx * dy2;
        c_ty += dt * dy2;
    }

    let final_value = post.last().unwrap().metric(metric);
    if post.len() < 2 {
        return MetricTrend {
            metric,
            baseline,
            final_value,
            max_residual: max_res,
            slope_per_iter: 0.0,
            slope_per_hour: 0.0,
            r_squared: 0.0,
        };
    }

    let slope_per_iter = if m2_x > 1e-12 { c_xy / m2_x } else { 0.0 };
    let slope_per_hour = if m2_t > 1e-12 { c_ty / m2_t } else { 0.0 };
    let raw_r2 = if m2_x > 1e-12 && m2_y > 1e-12 {
        (c_xy * c_xy) / (m2_x * m2_y)
    } else {
        0.0
    };
    let r_squared = if raw_r2.is_finite() {
        raw_r2.clamp(0.0, 1.0)
    } else {
        0.0
    };

    MetricTrend {
        metric,
        baseline,
        final_value,
        max_residual: max_res,
        slope_per_iter: if slope_per_iter.is_finite() { slope_per_iter } else { 0.0 },
        slope_per_hour: if slope_per_hour.is_finite() { slope_per_hour } else { 0.0 },
        r_squared,
    }
}
