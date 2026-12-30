// SPDX-License-Identifier: GPL-3.0-only
//! Pure, host-testable idle-park policy for Denim (`servers/denim`).
//!
//! When Denim is in normal (non-eager) production mode with `PRESSURE_NORMAL` and holds
//! zero paged-out pages, zero active slab pages, zero live tracked runs, and zero waiting
//! page faults, polling at `sys_wait_self_ticks(64)` (15.625 Hz) burns laptop battery with
//! no reclaim work to perform (`pace(PRESSURE_NORMAL, false)` takes 0 pages out).
//!
//! Instead, Denim parks event-driven in `sys_wait_self()` (0.0 Hz) and wakes immediately
//! on kernel `OP_PRESSURE` (sent edge-triggered from `kernel/src/program_frames.rs` when
//! free program frames cross `LOW` or `CRITICAL`), `OP_FAULT`, or `OP_RECALL`.
//!
//! Host-testable directly with:
//! `rustc --edition=2021 --test -O -D warnings -D dangerous_implicit_autorefs servers/denim/src/idle_wake.rs -o /tmp/denim_idle_wake_test && /tmp/denim_idle_wake_test`

/// Matches `sex_pdx::program_memory::PRESSURE_NORMAL`.
pub const PRESSURE_NORMAL: u64 = 0;
/// Matches `sex_pdx::program_memory::PRESSURE_LOW`.
pub const PRESSURE_LOW: u64 = 1;
/// Initial boot delay (ticks) before the first eager/normal scan when pressure is normal.
pub const BOOT_SCAN_DELAY_TICKS: u64 = 500;

/// Snapshot of Denim's current loop state used to decide whether to park in
/// event-driven `sys_wait_self()` (0.0 Hz) or stay on bounded timed ticks (`64`/`8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdleState {
    pub eager: bool,
    pub targets_empty: bool,
    pub waiting_empty: bool,
    pub pressure: u64,
    pub pages_out: u64,
    pub slabs: u64,
    pub runs_empty: bool,
}

impl IdleState {
    /// True when Denim has zero active reclaim, recall, compaction, or fault-wait work
    /// and can park cleanly in `sys_wait_self()` (0.0 Hz) until an `OP_PRESSURE`,
    /// `OP_FAULT`, or `OP_RECALL` notification arrives.
    #[inline]
    pub const fn can_park_idle(&self) -> bool {
        if !self.waiting_empty {
            return false;
        }
        if self.targets_empty {
            return true;
        }
        !self.eager
            && self.pressure == PRESSURE_NORMAL
            && self.pages_out == 0
            && self.slabs == 0
            && self.runs_empty
    }

    /// True when Denim is back at `PRESSURE_NORMAL` with nothing paged out, nothing to
    /// compact, and no waiting faults, so empty run tracking metadata can be dropped
    /// before parking at 0.0 Hz.
    #[inline]
    pub const fn can_clear_idle_runs(&self) -> bool {
        !self.eager
            && self.pressure == PRESSURE_NORMAL
            && self.pages_out == 0
            && self.slabs == 0
            && self.waiting_empty
    }
}

/// First scan deadline after startup: immediate (`0`) if the machine is already under
/// memory pressure (e.g., after a Denim restart during load), otherwise `now + 500`.
#[inline]
pub const fn initial_next_tick(now: u64, pressure: u64) -> u64 {
    if pressure >= PRESSURE_LOW {
        0
    } else {
        now.saturating_add(BOOT_SCAN_DELAY_TICKS)
    }
}

/// Deadline reset value on receiving kernel `OP_PRESSURE`: `0` forces an immediate
/// reclaim scan on the current loop iteration regardless of the previous `next` deadline.
#[inline]
pub const fn on_pressure_event() -> u64 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDLE: IdleState = IdleState {
        eager: false,
        targets_empty: false,
        waiting_empty: true,
        pressure: PRESSURE_NORMAL,
        pages_out: 0,
        slabs: 0,
        runs_empty: true,
    };

    #[test]
    fn idle_laptop_parks_at_zero_hz() {
        assert!(IDLE.can_park_idle());
        assert!(IDLE.can_clear_idle_runs());
    }

    #[test]
    fn empty_targets_parks_unless_faults_are_waiting() {
        assert!(IdleState { eager: true, targets_empty: true, pressure: 2, ..IDLE }.can_park_idle());
        assert!(!IdleState { targets_empty: true, waiting_empty: false, ..IDLE }.can_park_idle());
    }

    #[test]
    fn eager_pressure_out_slabs_runs_or_waiting_prevent_idle_park() {
        let active_cases = [
            IdleState { eager: true, ..IDLE },
            IdleState { waiting_empty: false, ..IDLE },
            IdleState { pressure: PRESSURE_LOW, ..IDLE },
            IdleState { pressure: 2, ..IDLE },
            IdleState { pages_out: 1, ..IDLE },
            IdleState { slabs: 1, ..IDLE },
            IdleState { runs_empty: false, ..IDLE },
        ];
        for state in active_cases {
            assert!(!state.can_park_idle(), "expected active wait for {state:?}");
        }
    }

    #[test]
    fn can_clear_idle_runs_requires_zero_out_slabs_normal_non_eager() {
        let with_empty_run = IdleState { runs_empty: false, ..IDLE };
        assert!(with_empty_run.can_clear_idle_runs());
        assert!(!IdleState { eager: true, ..with_empty_run }.can_clear_idle_runs());
        assert!(!IdleState { pressure: PRESSURE_LOW, ..with_empty_run }.can_clear_idle_runs());
        assert!(!IdleState { pages_out: 1, ..with_empty_run }.can_clear_idle_runs());
        assert!(!IdleState { slabs: 1, ..with_empty_run }.can_clear_idle_runs());
        assert!(!IdleState { waiting_empty: false, ..with_empty_run }.can_clear_idle_runs());
    }

    #[test]
    fn startup_and_pressure_wake_deadlines() {
        assert_eq!(initial_next_tick(100, PRESSURE_NORMAL), 600);
        assert_eq!(initial_next_tick(100, PRESSURE_LOW), 0);
        assert_eq!(initial_next_tick(100, 2), 0);
        assert_eq!(on_pressure_event(), 0);
    }
}
