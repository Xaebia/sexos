// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Night light on the evening schedule (megawave 6 P17).
use sex_pdx::desktop_look::{self as look, scheduled_level, NIGHT_SCHEDULED};

#[test]
fn off_by_day_full_at_night_stepping_at_dusk_and_dawn() {
    for chosen in 0..look::NIGHT_LEVELS {
        assert_eq!(scheduled_level(chosen, 12 * 60), 0, "noon");
        assert_eq!(scheduled_level(chosen, 7 * 60), 0, "07:00 is day");
        assert_eq!(scheduled_level(chosen, 18 * 60 + 59), 0, "18:59 is day");
        assert_eq!(scheduled_level(chosen, 20 * 60), chosen, "20:00 full");
        assert_eq!(scheduled_level(chosen, 0), chosen, "midnight");
        assert_eq!(scheduled_level(chosen, 5 * 60 + 59), chosen, "05:59");
        assert_eq!(scheduled_level(chosen, 19 * 60 + 59), chosen, "end of dusk hour reaches the chosen level");
    }
    // Level 3 rises one step per 20 minutes over the dusk hour and falls the same at dawn.
    assert_eq!(scheduled_level(3, 19 * 60), 1);
    assert_eq!(scheduled_level(3, 19 * 60 + 20), 2);
    assert_eq!(scheduled_level(3, 19 * 60 + 40), 3);
    assert_eq!(scheduled_level(3, 6 * 60), 3);
    assert_eq!(scheduled_level(3, 6 * 60 + 21), 2);
    assert_eq!(scheduled_level(3, 6 * 60 + 41), 1);
    assert_eq!(scheduled_level(3, 6 * 60 + 59), 1);
    // Never above the chosen level, never rising during the dawn hour.
    let mut last = 3;
    for m in 6 * 60..7 * 60 {
        let l = scheduled_level(3, m);
        assert!(l <= last && l <= 3);
        last = l;
    }
}

#[test]
fn schedule_applies_once_the_local_time_is_known() {
    // Always: the chosen level, whatever the time.
    assert!(look::set(0, 2));
    assert!(!look::night_scheduled());
    assert_eq!(look::night_level(), 2);
    assert!(!look::at_local_minute(12 * 60));
    assert_eq!(look::night_level(), 2);
    // Evenings: off at noon, the chosen level at night; a change is reported once.
    assert!(look::set(0, 2 | NIGHT_SCHEDULED));
    assert!(look::night_scheduled());
    assert_eq!(look::night_level(), 0);
    assert!(look::at_local_minute(22 * 60));
    assert_eq!(look::night_level(), 2);
    assert!(!look::at_local_minute(22 * 60 + 1));
    assert!(look::at_local_minute(8 * 60));
    assert_eq!(look::night_level(), 0);
    // Out of range levels are refused, scheduled or not.
    assert!(!look::set(0, 4 | NIGHT_SCHEDULED));
    assert!(!look::set_look(0, 4 | NIGHT_SCHEDULED, 0));
    assert!(look::set_look(0, 1 | NIGHT_SCHEDULED, 0));
}
