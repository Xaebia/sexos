// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
use sex_pdx::app_visibility::{decode, wire, Why, CLASS};

#[test]
fn visibility_words_round_trip_and_stay_apart_from_other_input() {
    assert_eq!(decode(wire(None), 0, CLASS), Some(None));
    for w in [Why::Minimized, Why::Workspace, Why::Tab, Why::Covered, Why::Locked] {
        assert_eq!(decode(wire(Some(w)), 0, CLASS), Some(Some(w)));
        assert_eq!(Why::from_u8(w as u8), Some(w));
    }
    // Resize (6), pointer (7) and key (1) words are never visibility words, and back.
    for class in [1, 5, 6, 7, 8] { assert_eq!(decode(wire(None), 0, class), None); }
    assert_eq!(sex_pdx::pixel_region::resize_decode(wire(None), 0, CLASS), None);
    assert_eq!(sex_pdx::app_pointer::Pointer::decode(wire(None), 0, CLASS), None);
    assert_eq!(decode(wire(None) | 9, 0, CLASS), None);
    assert_eq!(decode(1, 0, CLASS), None);
    assert_eq!(decode(wire(None), 1, CLASS), None);
}
