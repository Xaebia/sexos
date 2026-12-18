// SPDX-License-Identifier: GPL-3.0-only
//! Pure lid-transition policy for Silk-Shell (`#![no_std]`, host-tested).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LidAction {
    /// No external monitor active on lid close: preserve Rule 1 normal sleep.
    EnterSleep,
    /// External monitor active on lid close: stay awake in docked mode (eDP parked).
    DockedStayAwake,
    /// Lid opened after sleep: restore eDP and exit sleep.
    WakeAndRestore,
    /// Lid opened from docked mode (was not sleeping): restore eDP only.
    RestoreOnly,
}

/// Pure decision function for `lid_changed(open)`.
#[inline]
pub const fn decide_lid_action(
    open: bool,
    docked_by_display: Option<bool>,
    was_sleeping: bool,
) -> LidAction {
    if open {
        if was_sleeping {
            LidAction::WakeAndRestore
        } else {
            LidAction::RestoreOnly
        }
    } else if matches!(docked_by_display, Some(true)) {
        LidAction::DockedStayAwake
    } else {
        LidAction::EnterSleep
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rule1_single_monitor_lid_close_sleeps_and_open_wakes() {
        // Upgraded single-monitor machine: SexDisplay returns Some(false) (or None if unavailable).
        assert_eq!(decide_lid_action(false, Some(false), false), LidAction::EnterSleep);
        assert_eq!(decide_lid_action(false, None, false), LidAction::EnterSleep);
        assert_eq!(decide_lid_action(true, Some(false), true), LidAction::WakeAndRestore);
    }

    #[test]
    fn docked_mode_stays_awake_on_lid_close_and_restores_on_open() {
        assert_eq!(decide_lid_action(false, Some(true), false), LidAction::DockedStayAwake);
        assert_eq!(decide_lid_action(true, Some(false), false), LidAction::RestoreOnly);
    }
}
