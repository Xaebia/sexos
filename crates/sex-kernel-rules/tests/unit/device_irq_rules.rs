// SPDX-License-Identifier: GPL-3.0-only
//! Unit tests of `crates/sex-kernel-rules/src/device_irq_rules.rs`, included there under `cfg(test)`.
use super::*;

#[test]
fn msi_ioapic_and_msix_window_encoding() {
    assert_eq!(msi_address(0), 0xFEE0_0000);
    assert_eq!(msi_address(7), 0xFEE0_7000);
    assert_eq!(msi_address(0x1ff), 0xFEEF_F000);
    assert_eq!(vector_num(0), 0x50);
    assert_eq!(vector_num(63), 0x8F);

    assert_eq!(
        ioapic_rte(2, 3, true, true),
        (0x52 | (1 << 15) | (1 << 13) | (1 << 16), 3 << 24)
    );
    assert_eq!(
        ioapic_rte(4, 0x105, false, false),
        (0x54 | (1 << 16), 5 << 24)
    );

    assert_eq!(
        msix_table_window(0xF000_0000, 0x2000, 4, 0x4000),
        Some((0xF000_2000, 0x1000, 0))
    );
    assert_eq!(
        msix_table_window(0xF000_0000, 0x800, 2, 0x1000),
        Some((0xF000_0000, 0x1000, 0x800))
    );
    assert_eq!(
        msix_table_window(0xF000_0000, 0xFF0, 2, 0x2000),
        Some((0xF000_0000, 0x2000, 0xFF0))
    );
    assert_eq!(msix_table_window(0xF000_0000, 0x1000, 1, 0x1000), None);
}

#[test]
fn allocate_bounds_and_exhaustion() {
    let router = IrqRouter::<8>::new();
    assert_eq!(router.allocate(1, 0), None);
    assert_eq!(router.allocate(8, 1), None);
    assert_eq!(router.allocate(1, 4), Some((0, 0)));
    assert_eq!(router.allocate(1, 2), Some((4, 4)));
    assert_eq!(router.allocate(2, 58), Some((6, 0)));
    assert_eq!(router.allocate(3, 1), None);
    assert_eq!(router.allocate(1, 1), None);
}

#[test]
fn allocate_per_service_bit_limit() {
    let router = IrqRouter::<4>::new();
    assert_eq!(router.allocate(0, 64), Some((0, 0)));
    assert_eq!(router.allocate(0, 1), None);
}

#[test]
fn dispatch_pending_take_clear_and_fired() {
    let router = IrqRouter::<4>::new();
    assert_eq!(router.allocate(2, 2), Some((0, 0)));
    assert!(!router.pending(2));
    assert!(!router.pending(99));

    assert_eq!(
        router.dispatch(0, |_, _, _, _| unreachable!()),
        FireOutcome::Pending {
            pd: 2,
            bit: 0,
            first: true
        }
    );
    assert!(router.pending(2));
    assert_eq!(router.fired(0), 1);

    assert_eq!(
        router.dispatch(0, |_, _, _, _| unreachable!()),
        FireOutcome::Pending {
            pd: 2,
            bit: 0,
            first: false
        }
    );
    assert_eq!(
        router.dispatch(1, |_, _, _, _| unreachable!()),
        FireOutcome::Pending {
            pd: 2,
            bit: 1,
            first: true
        }
    );
    assert_eq!(router.take_pending(2), 0b11);
    assert!(!router.pending(2));
    assert_eq!(router.take_pending(2), 0);

    router.dispatch(1, |_, _, _, _| unreachable!());
    assert!(router.pending(2));
    router.clear_pending(2);
    router.clear_pending(99);
    assert!(!router.pending(2));

    assert_eq!(
        router.dispatch(10, |_, _, _, _| unreachable!()),
        FireOutcome::Unrouted
    );
}

#[test]
fn dispatch_bound_delivered_unbind_and_stale_fallback() {
    let router = IrqRouter::<4>::new();
    let (vec, _) = router.allocate(1, 1).unwrap();

    router.set_bound(vec, Some((12, 0xABCD, 7, 5)));
    let mut seen = None;
    let outcome = router.dispatch(vec, |entry, obj, gen, mask| {
        seen = Some((entry, obj, gen, mask));
        true
    });
    assert_eq!(outcome, FireOutcome::BoundDelivered);
    assert_eq!(seen, Some((12, 0xABCD, 7, 1u64 << 5)));
    assert!(!router.pending(1));
    assert_eq!(router.fired(vec), 1);

    // Stale notification returns false: auto-unbinds and falls back to pending bit.
    assert_eq!(
        router.dispatch(vec, |_, _, _, _| false),
        FireOutcome::Pending {
            pd: 1,
            bit: 0,
            first: false
        }
    );
    assert_eq!(router.take_pending(1), 1);
    assert_eq!(
        router.dispatch(vec, |_, _, _, _| panic!("should have unbound")),
        FireOutcome::Pending {
            pd: 1,
            bit: 0,
            first: false
        }
    );

    router.set_bound(vec, Some((3, 9, 1, 2)));
    router.set_bound(vec, None);
    assert_eq!(
        router.dispatch(vec, |_, _, _, _| panic!("explicitly unbound")),
        FireOutcome::Pending {
            pd: 1,
            bit: 0,
            first: false
        }
    );
}

#[test]
fn line_table_and_line_rte_rules() {
    let mut table = LineTable::new();
    for i in 0..MAX_LINES_TOTAL {
        let line = Line {
            pd: (i % 2) as u32,
            vector: i,
            bit: i as u8,
            apic: 0,
            gsi: None,
        };
        assert!(table.reserve_with(|| Some(line)).is_some());
    }
    let mut called = false;
    assert!(table
        .reserve_with(|| {
            called = true;
            Some(Line {
                pd: 0,
                vector: 8,
                bit: 8,
                apic: 0,
                gsi: None,
            })
        })
        .is_none());
    assert!(!called);

    assert!(!table.gsi_taken(7));
    let line = table.get_mut(1, 1).unwrap();
    assert_eq!(line.vector, 3);
    line.gsi = Some(7);
    assert!(table.gsi_taken(7));
    assert!(!table.gsi_taken(8));
    assert!(table.get_mut(1, 4).is_none());

    let router = IrqRouter::<4>::new();
    assert_eq!(router.line_rte(3), None);
    router.set_line_rte(3, 0xFEC0_0000, 7, true);
    assert_eq!(router.line_rte(3), Some((0xFEC0_0000, 0x10 + 14, true)));

    router.set_line_rte(4, 0xFEC0_1000, 3, false);
    assert_eq!(router.line_rte(4), Some((0xFEC0_1000, 0x10 + 6, false)));
}
