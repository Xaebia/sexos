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

/// Pure state transition helper used by `power.rs::lid_changed(open)` and host tests.
/// Returns `(action, sleep_ctl)` where `sleep_ctl == Some(true)` invokes `CTL_SLEEP 1`,
/// `Some(false)` invokes `CTL_SLEEP 0`, and `None` leaves sleep state untouched.
#[inline]
pub fn apply_lid_transition(
    open: bool,
    docked_by_display: Option<bool>,
    sleeping: &mut bool,
) -> (LidAction, Option<bool>) {
    let action = decide_lid_action(open, docked_by_display, *sleeping);
    let sleep_ctl = match action {
        LidAction::DockedStayAwake => None,
        LidAction::EnterSleep => {
            if *sleeping {
                None
            } else {
                *sleeping = true;
                Some(true)
            }
        }
        LidAction::WakeAndRestore => {
            *sleeping = false;
            Some(false)
        }
        LidAction::RestoreOnly => None,
    };
    (action, sleep_ctl)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rule1_single_monitor_lid_close_sleeps_and_open_wakes() {
        // Upgraded single-monitor machine: SexDisplay returns Some(false) (or None if unavailable).
        let mut sleeping = false;
        assert_eq!(
            apply_lid_transition(false, Some(false), &mut sleeping),
            (LidAction::EnterSleep, Some(true))
        );
        assert!(sleeping, "closing lid without external monitor must suspend");

        assert_eq!(
            apply_lid_transition(true, Some(false), &mut sleeping),
            (LidAction::WakeAndRestore, Some(false))
        );
        assert!(!sleeping, "opening lid must exit sleep");

        // SexDisplay unreachable -> identical fallback to master sleep behavior.
        assert_eq!(
            apply_lid_transition(false, None, &mut sleeping),
            (LidAction::EnterSleep, Some(true))
        );
        assert!(sleeping);
    }

    #[test]
    fn docked_mode_stays_awake_on_lid_close_and_restores_on_open() {
        let mut sleeping = false;
        assert_eq!(
            apply_lid_transition(false, Some(true), &mut sleeping),
            (LidAction::DockedStayAwake, None)
        );
        assert!(
            !sleeping,
            "closing lid with an active external monitor must NOT suspend"
        );

        assert_eq!(
            apply_lid_transition(true, Some(false), &mut sleeping),
            (LidAction::RestoreOnly, None)
        );
        assert!(!sleeping);
    }
}
