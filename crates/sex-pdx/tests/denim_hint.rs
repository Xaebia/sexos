// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Wire protocol and validation tests for `sex_pdx::denim::hint_cold`.
use sex_pdx::denim::{hint_cold, HINT_COLD, INVALID, MAX_HINT_PAGES, OP_HINT_COLD};

#[test]
fn hint_cold_rejects_unaligned_and_out_of_bounds_locally() {
    assert_eq!(HINT_COLD, 7);
    assert_eq!(OP_HINT_COLD, 0x3D4);
    assert_eq!(MAX_HINT_PAGES, 256);

    // Unaligned VA is rejected before touching any syscall.
    assert_eq!(hint_cold(0x10_0001, 1), INVALID);
    assert_eq!(hint_cold(0x10_0FFF, 4), INVALID);
    // Zero pages or > MAX_HINT_PAGES rejected.
    assert_eq!(hint_cold(0x10_0000, 0), INVALID);
    assert_eq!(hint_cold(0x10_0000, MAX_HINT_PAGES + 1), INVALID);
    // Valid aligned range falls back cleanly to u64::MAX on non-SexOS hosts.
    assert_eq!(hint_cold(0x10_0000, 1), u64::MAX);
    assert_eq!(hint_cold(0x10_0000, MAX_HINT_PAGES), u64::MAX);
}
