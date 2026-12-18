// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The program row pool's slot map and call words.
use sex_pdx::app_catalog::{self, App};
use sex_pdx::program_pool::*;

#[test]
fn the_rows_are_the_catalogs_program_rows_in_order() {
    let mut rows: Vec<_> = app_catalog::INCARNATIONS.iter().filter(|i| i.app == App::Program).collect();
    rows.sort_by_key(|i| i.ordinal);
    assert_eq!(rows.iter().map(|i| i.target).collect::<Vec<_>>(), TARGETS);
    for (row, target) in TARGETS.iter().enumerate() {
        assert_eq!(row_of(*target), Some(row));
        assert_eq!(target_of(row), Some(*target));
    }
    assert_eq!(row_of(12), None);
    assert_eq!(row_of(0), None);
    assert_eq!(target_of(ROWS), None);
}

#[test]
fn the_slot_map_is_the_agreed_one() {
    assert_eq!(slot(Holder::Shell, Grant::Lifecycle, 0), Some(264));
    assert_eq!(slot(Holder::Shell, Grant::Route, 0), Some(267));
    assert_eq!(slot(Holder::Shell, Grant::Close, 32), Some(264 + 4 * 32 + 1));
    assert_eq!(slot(Holder::Display, Grant::Text, 5), Some(264 + 15 + 2));
    assert_eq!(slot(Holder::Bell, Grant::Ring, 5), Some(264 + 10 + 1));
    assert_eq!(slot(Holder::Pager, Grant::Lifecycle, 32), Some(296));
    assert_eq!(slot(Holder::Files, Grant::Provider, 0), Some(401));
    assert_eq!(slot(Holder::Net, Grant::Lifecycle, 32), Some(464));
    assert_eq!(slot(Holder::Pager, Grant::Ring, 0), None);
    assert_eq!(slot(Holder::Shell, Grant::Lifecycle, ROWS), None);
    assert_eq!(region(Holder::Files, 0), Some(0x5009));
    assert_eq!(region(Holder::Net, 2), Some(0x510E));
    assert_eq!(region(Holder::Shell, 0), None);
}

#[test]
fn no_two_grants_of_a_holder_share_a_slot_and_every_slot_reads_back() {
    for holder in HOLDERS {
        let mut seen = std::collections::BTreeSet::new();
        for row in 0..ROWS {
            for grant in holder.grants() {
                let at = slot(holder, *grant, row).unwrap();
                assert!(seen.insert(at), "{holder:?} slot {at} twice");
                assert!(at >= holder.base() && at < holder.end() && at < TABLE_SLOTS);
                assert_eq!(of_slot(holder, at), Some((row, *grant)));
            }
        }
        assert_eq!(seen.len(), holder.end() - holder.base());
        assert_eq!(of_slot(holder, holder.base() - 1), None);
        assert_eq!(of_slot(holder, holder.end()), None);
        assert!(!seen.contains(&POOL_SLOT));
    }
    // Files and Net keep their Spindle and browser provider slots below the pool.
    assert!(Holder::Files.base() > 351);
}

#[test]
fn a_list_word_round_trips_and_a_wrong_one_is_refused() {
    let entry = Entry { row: 9, target: 56, task: 0x1234_5678, state: State::Running };
    assert_eq!(Entry::unpack(entry.pack()), Some(entry));
    let free = Entry { row: 0, target: 41, task: 0, state: State::Free };
    assert_ne!(free.pack(), 0);
    assert_eq!(Entry::unpack(free.pack()), Some(free));
    assert_eq!(Entry::unpack(0), None);
    assert_eq!(Entry::unpack(Entry { target: 57, ..entry }.pack()), None, "target of another row");
    assert_eq!(Entry::unpack(Entry { row: ROWS as u8, ..entry }.pack()), None);
    assert_eq!(Entry::unpack(Entry { task: 0, ..entry }.pack()), None, "a running row has a task");
    assert_eq!(Entry::unpack(Entry { task: 7, ..free }.pack()), None, "a free row has none");
    assert_eq!(Entry::unpack(entry.pack() | 7 << 56), None);
    let open = Entry { row: 1, target: 42, task: 0, state: State::Open };
    assert_eq!(Entry::unpack(open.pack()), Some(open));
    assert_eq!(Entry::unpack(Entry { task: 7, ..open }.pack()), None, "an open row has no run");
    assert_eq!(POOL_SLOT, 239);

    let ending = Entry { row: 10, target: 57, task: 3, state: State::Ending };
    assert_eq!(list_decode([entry.pack(), ending.pack(), 0, 11]), Some(([Some(entry), Some(ending), None], 11)));
    assert_eq!(list_decode([0, 0, 0, ROWS as u64]), Some(([None; 3], ROWS)));
    assert_eq!(list_decode([entry.pack(), 0, ending.pack(), 11]), None, "a gap");
    assert_eq!(list_decode([entry.pack(), 0, 0, ROWS as u64 + 1]), None);
}

#[test]
fn an_open_answer_must_name_a_real_row_and_its_target() {
    assert_eq!(opened([9, 56]), Some(Opened { row: 9, target: 56 }));
    assert_eq!(opened([9, 57]), None);
    assert_eq!(opened([ROWS as u64, 56]), None);
    assert_eq!(opened([9, 56 | 1 << 32]), None);
}

#[test]
fn the_operations_do_not_collide_with_the_lifecycle_queries() {
    // `SYS_INFO` on a lifecycle slot takes 0 (info) and 1 (catalog) in the same word.
    for op in [OPEN, CLOSE, LIST] { assert!(op > 1); }
    assert_eq!(SYS, sex_pdx::app_lifecycle::SYS_INFO);
}
