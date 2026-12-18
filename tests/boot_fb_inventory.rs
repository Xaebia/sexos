// SPDX-License-Identifier: GPL-3.0-only
#[path = "../crates/sex-kernel-rules/src/boot_fb_inventory.rs"] mod boot_fb_inventory;
use boot_fb_inventory::Inventory as Inv;
const MAX_FRAMES: usize = 4;
type Inventory = Inv<MAX_FRAMES>;

const H: u64 = 0xffff_8000_0000_0000;

#[test]
fn checks_whole_frame_against_conservative_bar_extents() {
    let bars = [0x8300_0000, 0x60_0000_0000, 0x62_0000_0000];
    let disjoint = |base, bytes, bars| {
        Inventory::capture(H, [(H + base, bytes, 1)].into_iter(), |_, _| true)
            .unwrap().disjoint_from_bars(bars)
    };
    assert_eq!(disjoint(0x40_0000_0000, 0x7e_9000, bars), Some(true));
    assert_eq!(disjoint(bars[1] + 4096, 4096, bars), Some(false));
    assert_eq!(disjoint(bars[0] - 4096, 8192, bars), Some(false));
    assert_eq!(disjoint(bars[0] - 4096, 4096, bars), Some(true));
    assert_eq!(disjoint(0x1000, 4096, [0, bars[1], bars[2]]), None);
    assert_eq!(disjoint(0x1000, 4096, [1 << 63, bars[1], bars[2]]), None);
}

#[test]
fn checks_entire_inventory_before_exporting_owned_geometry() {
    let rows = [(H + 0x1000, 64, 4), (H + 0x4000, 128, 4), (H + 0x4000, 256, 4)];
    let inv = Inventory::capture(H, rows.into_iter(), |base, end| base < end && end <= 0x5000).unwrap();
    assert_eq!(inv.console(0x4000, 0x2000), Some([3, 0x4000, 256, 4]));
    assert_eq!(inv.console(0x8000, 0x2000), Some([3, 0, 0, 0]));
    assert!(Inventory::capture(H, rows.into_iter(), |base, _| base == 0x4000).is_none());
    let both = [(H + 0x1000, 4, 1), (H + 0x2000 + (16 << 20), 4, 1)];
    let inv = Inventory::capture(H, both.into_iter(), |_, _| true).unwrap();
    assert!(inv.console(0x1000, 0x2000).is_none());
}

#[test]
fn rejects_incomplete_or_invalid_geometry() {
    for row in [(H - 1, 4, 1), (u64::MAX, 4, 1), (H + 1, 0, 1), (H + 1, u64::MAX, 2)] {
        assert!(Inventory::capture(H, [row].into_iter(), |_, _| true).is_none());
    }
    assert!(Inventory::capture(H, [(H + 1, 4, 1); MAX_FRAMES + 1].into_iter(), |_, _| true).is_none());
    assert!(Inventory::capture(0, [].into_iter(), |_, _| true).is_none());
    let empty = Inventory::capture(H, [].into_iter(), |_, _| true).unwrap();
    assert_eq!(empty.console(1, 2), Some([0; 4]));
}
