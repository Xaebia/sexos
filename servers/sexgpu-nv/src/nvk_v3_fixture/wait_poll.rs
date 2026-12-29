// SPDX-License-Identifier: GPL-3.0-only
//! Two-tier adaptive low-power polling helper for NVK v3 `WaitPoint`.
//!
//! Replaces the flat 4,096-iteration `core::hint::spin_loop()` busy-wait with:
//! - **Tier 1 (`fast_pause_iters`):** short `core::hint::spin_loop()` (`PAUSE`)
//!   burst for immediate (<2 us) completions, checking the semaphore every
//!   `check_stride` iterations (and at the end of Tier 1 if not stride-aligned).
//! - **Tier 2 (`tpause_rounds`):** bounded `WaitDoorbell::timed_pause` quanta
//!   (`TPAUSE` C0.1 on Intel `WAITPKG`, stack-local `MONITORX`/`MWAITX` on AMD Zen,
//!   bounded `PAUSE` fallback on QEMU/legacy CPUs) across the 15-150 us GPU frame
//!   retirement window, cutting core power and SMT interference while preserving
//!   sub-5 us retirement latency.
//!
//! Why `timed_pause` instead of `UMONITOR`/`UMWAIT` directly on the GPU semaphore:
//! GPU release semaphores may live in WC/uncacheable BAR or PCIe-coherent DMA
//! memory, whereas `TPAUSE` (and stack-local `MONITORX`/`MWAITX`) operates
//! identically on any semaphore memory type with zero risk of missed cache-line
//! snoops or `#GP` faults.

#![deny(warnings)]

/// Budget controlling the two-tier adaptive poll loop before kernel MSI sleep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdaptiveSpinBudget {
    /// Tier 1: `core::hint::spin_loop()` iterations for immediate (<2 us) hits.
    pub fast_pause_iters: u32,
    /// Semaphore poll cadence inside Tier 1 (clamped to `>= 1`).
    pub check_stride: u32,
    /// Tier 2: number of `timed_pause` rounds across the 15-150 us GPU window.
    pub tpause_rounds: u32,
    /// TSC delta per Tier-2 `timed_pause` quantum (`12_000` ~= 4 us @ 3 GHz).
    pub tpause_tsc_delta: u64,
}

/// Production budget tuned for RTX 3070 P0 frame retirement (~128 us Tier-2
/// window @ 3 GHz after 64 immediate `PAUSE` spins).
pub const DEFAULT_BUDGET: AdaptiveSpinBudget = AdaptiveSpinBudget {
    fast_pause_iters: 64,
    check_stride: 16,
    tpause_rounds: 32,
    tpause_tsc_delta: 12_000,
};

/// Polls `is_done` across Tier 1 (`spin_loop`) and Tier 2 (`timed_pause`).
///
/// Returns `Some(total_steps)` as soon as `is_done()` observes completion (where
/// `0` means already complete before pausing, `1..=fast_pause_iters` means Tier 1,
/// and `fast_pause_iters + 1..` counts Tier-1 iterations plus Tier-2 rounds).
/// Returns `None` if still pending so the caller falls through to kernel MSI sleep.
#[inline]
pub fn poll_until_done<F, P>(
    budget: AdaptiveSpinBudget,
    mut is_done: F,
    mut timed_pause: P,
) -> Option<u32>
where
    F: FnMut() -> bool,
    P: FnMut(u64),
{
    if is_done() {
        return Some(0);
    }

    let stride = budget.check_stride.max(1);
    let mut steps = 0u32;

    // Tier 1: short PAUSE burst for immediate (<2 us) completions.
    for i in 1..=budget.fast_pause_iters {
        core::hint::spin_loop();
        steps = steps.saturating_add(1);
        if i % stride == 0 && is_done() {
            return Some(steps);
        }
    }
    if budget.fast_pause_iters > 0 && budget.fast_pause_iters % stride != 0 && is_done() {
        return Some(steps);
    }

    // Tier 2: bounded timed pauses across the 15-150 us GPU retirement window.
    for _ in 0..budget.tpause_rounds {
        timed_pause(budget.tpause_tsc_delta);
        steps = steps.saturating_add(1);
        if is_done() {
            return Some(steps);
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;

    #[test]
    fn immediate_hit_skips_all_pauses() {
        let checks = Cell::new(0u32);
        let pauses = Cell::new(0u32);

        let res = poll_until_done(
            DEFAULT_BUDGET,
            || {
                checks.set(checks.get() + 1);
                true
            },
            |_| pauses.set(pauses.get() + 1),
        );

        assert_eq!(res, Some(0));
        assert_eq!(checks.get(), 1);
        assert_eq!(pauses.get(), 0);
    }

    #[test]
    fn tier1_hit_on_stride_boundary() {
        let checks = Cell::new(0u32);
        let pauses = Cell::new(0u32);

        // Checks occur at iter 0 (#1), 16 (#2), 32 (#3).
        let res = poll_until_done(
            DEFAULT_BUDGET,
            || {
                let n = checks.get() + 1;
                checks.set(n);
                n == 3
            },
            |_| pauses.set(pauses.get() + 1),
        );

        assert_eq!(res, Some(32));
        assert_eq!(checks.get(), 3);
        assert_eq!(pauses.get(), 0);
    }

    #[test]
    fn tier1_checks_remainder_at_end_without_double_polling() {
        // Non-multiple: checks at 0 (#1) and 10 (#2).
        let checks = Cell::new(0u32);
        let budget = AdaptiveSpinBudget {
            fast_pause_iters: 10,
            check_stride: 16,
            tpause_rounds: 2,
            tpause_tsc_delta: 4_000,
        };
        let res = poll_until_done(
            budget,
            || {
                let n = checks.get() + 1;
                checks.set(n);
                n == 2
            },
            |_| panic!("should finish at end of tier 1"),
        );
        assert_eq!(res, Some(10));
        assert_eq!(checks.get(), 2);

        // Exact multiple: checks strictly at 0, 16, 32 (3 total, no duplicate check at 32).
        let checks_exact = Cell::new(0u32);
        let exact_budget = AdaptiveSpinBudget {
            fast_pause_iters: 32,
            check_stride: 16,
            tpause_rounds: 0,
            tpause_tsc_delta: 4_000,
        };
        let res_exact = poll_until_done(
            exact_budget,
            || {
                checks_exact.set(checks_exact.get() + 1);
                false
            },
            |_| panic!("no tier 2 rounds configured"),
        );
        assert_eq!(res_exact, None);
        assert_eq!(checks_exact.get(), 3);
    }

    #[test]
    fn tier2_hit_reports_exact_rounds_and_delta() {
        let budget = AdaptiveSpinBudget {
            fast_pause_iters: 64,
            check_stride: 16,
            tpause_rounds: 8,
            tpause_tsc_delta: 12_000,
        };
        let checks = Cell::new(0u32);
        let rounds = Cell::new(0u32);
        let seen_deltas = Cell::new([0u64; 8]);

        // Tier 1 performs 5 checks (0, 16, 32, 48, 64); Tier 2 hits after round 3 (#8).
        let res = poll_until_done(
            budget,
            || {
                let n = checks.get() + 1;
                checks.set(n);
                n == 8
            },
            |delta| {
                let idx = rounds.get() as usize;
                let mut arr = seen_deltas.get();
                arr[idx] = delta;
                seen_deltas.set(arr);
                rounds.set(rounds.get() + 1);
            },
        );

        assert_eq!(res, Some(64 + 3));
        assert_eq!(checks.get(), 8);
        assert_eq!(rounds.get(), 3);
        assert_eq!(
            seen_deltas.get(),
            [12_000, 12_000, 12_000, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn miss_exhausts_both_tiers_and_returns_none() {
        let budget = AdaptiveSpinBudget {
            fast_pause_iters: 32,
            check_stride: 16,
            tpause_rounds: 4,
            tpause_tsc_delta: 9_000,
        };
        let checks = Cell::new(0u32);
        let rounds = Cell::new(0u32);
        let bad_delta = Cell::new(false);

        let res = poll_until_done(
            budget,
            || {
                checks.set(checks.get() + 1);
                false
            },
            |delta| {
                if delta != 9_000 {
                    bad_delta.set(true);
                }
                rounds.set(rounds.get() + 1);
            },
        );

        assert_eq!(res, None);
        // Checks at 0, 16, 32 (3) + 4 Tier-2 rounds (4) = 7.
        assert_eq!(checks.get(), 7);
        assert_eq!(rounds.get(), 4);
        assert!(!bad_delta.get());
    }

    #[test]
    fn zero_stride_and_zero_budgets_never_panic() {
        // check_stride == 0 clamps to 1 (checks at 0, 1, 2, 3, 4).
        let checks = Cell::new(0u32);
        let stride_zero = AdaptiveSpinBudget {
            fast_pause_iters: 4,
            check_stride: 0,
            tpause_rounds: 0,
            tpause_tsc_delta: 1_000,
        };
        assert_eq!(
            poll_until_done(
                stride_zero,
                || {
                    checks.set(checks.get() + 1);
                    false
                },
                |_| panic!("unexpected tier 2"),
            ),
            None
        );
        assert_eq!(checks.get(), 5);

        // Both tiers zero: single immediate check for miss and hit.
        let zero_both = AdaptiveSpinBudget {
            fast_pause_iters: 0,
            check_stride: 0,
            tpause_rounds: 0,
            tpause_tsc_delta: 0,
        };
        let c0 = Cell::new(0u32);
        assert_eq!(
            poll_until_done(
                zero_both,
                || {
                    c0.set(c0.get() + 1);
                    false
                },
                |_| panic!("unexpected tier 2"),
            ),
            None
        );
        assert_eq!(c0.get(), 1);
        assert_eq!(
            poll_until_done(zero_both, || true, |_| panic!("unexpected tier 2")),
            Some(0)
        );

        // Zero Tier 1, non-zero Tier 2: jumps directly to timed_pause.
        let tier2_only = AdaptiveSpinBudget {
            fast_pause_iters: 0,
            check_stride: 16,
            tpause_rounds: 3,
            tpause_tsc_delta: 256,
        };
        let c2 = Cell::new(0u32);
        let p2 = Cell::new(0u32);
        assert_eq!(
            poll_until_done(
                tier2_only,
                || {
                    let n = c2.get() + 1;
                    c2.set(n);
                    n == 3
                },
                |d| {
                    assert_eq!(d, 256);
                    p2.set(p2.get() + 1);
                },
            ),
            Some(2)
        );
        assert_eq!(c2.get(), 3);
        assert_eq!(p2.get(), 2);
    }

    #[test]
    fn real_wait_doorbell_timed_pause_integration() {
        let doorbell = sex_io_ring::WaitDoorbell::detect();
        let budget = AdaptiveSpinBudget {
            fast_pause_iters: 8,
            check_stride: 4,
            tpause_rounds: 3,
            tpause_tsc_delta: 256,
        };

        // Immediate completion skips timed_pause.
        assert_eq!(
            poll_until_done(budget, || true, |d| doorbell.timed_pause(d)),
            Some(0)
        );

        // Tier-2 completion runs real WaitDoorbell::timed_pause and succeeds.
        let checks = Cell::new(0u32);
        let res = poll_until_done(
            budget,
            || {
                let n = checks.get() + 1;
                checks.set(n);
                // Tier 1 checks at 0 (#1), 4 (#2), 8 (#3); Tier 2 round 2 is #5.
                n == 5
            },
            |d| doorbell.timed_pause(d),
        );
        assert_eq!(res, Some(8 + 2));

        // Exhaustion returns None cleanly with real hardware/fallback backend.
        assert_eq!(
            poll_until_done(budget, || false, |d| doorbell.timed_pause(d)),
            None
        );
    }
}
