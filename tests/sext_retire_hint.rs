// SPDX-License-Identifier: GPL-3.0-only
//! The pager's reading of a retire answer, with the real rule file.
#[path = "../servers/sext/src/retire_hint.rs"] mod retire_hint;
#[path = "../crates/sex-pdx/src/app_catalog.rs"] #[allow(dead_code)] pub mod app_catalog;
#[path = "../crates/sex-pdx/src/app_lifecycle.rs"] #[allow(dead_code)] mod wire;
use retire_hint::{verdict, Verdict, LIVE, RETRY};

#[test] fn the_rule_uses_the_wire_numbers() { assert_eq!((RETRY, LIVE), (wire::RETRY, wire::LIVE)); }

#[test] fn the_hinted_run_retires() {
    assert_eq!(verdict(71, Ok((71, 0))), Verdict::Retired(false));
    assert_eq!(verdict(71, Ok((71, 8192))), Verdict::Retired(true));
}

#[test] fn a_run_still_winding_down_is_asked_again() { assert_eq!(verdict(71, Err(RETRY)), Verdict::Wait); }

/// Merge queue job 158750265657: row 43 was retired, a repeated hint for the old run was
/// still unread, the row's next run began, and the retire answered LIVE.
#[test] fn a_hint_for_a_run_the_row_has_left_is_dropped() {
    assert_eq!(verdict(71, Err(LIVE)), Verdict::Stale);
    // The next run can also have ended and retired before the old copy is read.
    assert_eq!(verdict(71, Ok((72, 0))), Verdict::Stale);
    assert_eq!(verdict(71, Ok((72, 8192))), Verdict::Stale);
}

#[test] fn any_other_refusal_is_still_a_fault() {
    for status in [wire::INVALID, wire::DENIED, 4, 6, u64::MAX] { assert_eq!(verdict(71, Err(status)), Verdict::Broken(status)); }
}
