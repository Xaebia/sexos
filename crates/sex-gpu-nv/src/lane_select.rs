// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Pure selection of an NVK v3 producer lane for one incoming PDX call.
//!
//! This is deliberately independent of `Service`/RM state so it can be
//! exhaustively host-tested. `present` says which lanes exist, `has_client`
//! says the calling PD already owns a session on that lane, `active` is the
//! lane's current client count, and `quarantined` excludes a lane whose
//! channel faulted but has not been rebuilt. An `Open` takes the first live,
//! empty lane; every other call goes to the caller's existing lane.

pub const MULTI_LANES: usize = 2;

pub fn choose_lane(
    present: [bool; MULTI_LANES],
    has_client: [bool; MULTI_LANES],
    active: [usize; MULTI_LANES],
    quarantined: [bool; MULTI_LANES],
    opening: bool,
) -> Option<usize> {
    for i in 0..MULTI_LANES {
        if present[i] && has_client[i] {
            return Some(i);
        }
    }
    if opening {
        return (0..MULTI_LANES)
            .find(|&i| present[i] && !quarantined[i] && active[i] == 0);
    }
    if let Some(i) = (0..MULTI_LANES).find(|&i| present[i] && !quarantined[i]) {
        return Some(i);
    }
    if present[0] { Some(0) } else { None }
}

#[cfg(test)]
mod tests {
    use super::choose_lane;

    #[test]
    fn open_takes_first_empty_live_lane_and_second_open_gets_other()
    {
        assert_eq!(choose_lane([true, true], [false, false], [0, 0], [false, false], true), Some(0));
        assert_eq!(choose_lane([true, true], [false, false], [1, 0], [false, false], true), Some(1));
        assert_eq!(choose_lane([true, true], [false, false], [1, 1], [false, false], true), None);
    }

    #[test]
    fn existing_client_stays_on_its_lane_not_lane_zero()
    {
        assert_eq!(choose_lane([true, true], [false, true], [1, 1], [false, false], false), Some(1));
        assert_eq!(choose_lane([true, true], [true, false], [1, 1], [false, false], false), Some(0));
    }

    #[test]
    fn quarantined_lane_is_skipped_for_new_and_unknown_work()
    {
        assert_eq!(choose_lane([true, true], [false, false], [0, 0], [true, false], true), Some(1));
        assert_eq!(choose_lane([true, true], [false, false], [0, 0], [false, true], true), Some(0));
        assert_eq!(choose_lane([true, true], [false, false], [0, 0], [true, true], true), None);
        assert_eq!(choose_lane([true, true], [false, false], [0, 0], [true, false], false), Some(1));
        assert_eq!(choose_lane([true, true], [true, false], [1, 1], [true, false], false), Some(0));
    }

    #[test]
    fn single_lane_runtime_keeps_old_behaviour()
    {
        assert_eq!(choose_lane([true, false], [false, false], [0, 0], [false, false], true), Some(0));
        assert_eq!(choose_lane([true, false], [false, false], [1, 0], [false, false], true), None);
        assert_eq!(choose_lane([true, false], [false, false], [0, 0], [true, false], false), Some(0));
    }
}
