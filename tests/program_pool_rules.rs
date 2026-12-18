// SPDX-License-Identifier: GPL-3.0-only
//! Host test of the program row pool rules.
#[path = "../crates/sex-program-rules/src/program_pool.rs"]
mod program_pool;
use program_pool::*;

#[test]
fn open_takes_the_lowest_row_and_prefers_a_used_one() {
    let mut pool = Pool::<4>::new();
    assert_eq!(pool.reserve(), Ok((0, false)));
    assert_eq!(pool.reserve(), Ok((1, false)));
    pool.opened(0).unwrap(); pool.loaded(0, 70).unwrap();
    pool.opened(1).unwrap(); pool.loaded(1, 71).unwrap();
    pool.ended(1, 71, 0).unwrap();
    assert_eq!(pool.close(1), OK);
    assert_eq!(pool.row(1), Some(Row::Free { used: true }));
    // Row 1 has a domain and view already: it is taken before fresh rows 2 and 3.
    assert_eq!(pool.reserve(), Ok((1, true)));
    assert_eq!(pool.reserve(), Ok((2, false)));
}

#[test]
fn a_full_pool_refuses_and_changes_nothing() {
    let mut pool = Pool::<2>::new();
    for task in [5, 6] { let (row, _) = pool.reserve().unwrap(); pool.opened(row).unwrap(); pool.loaded(row, task).unwrap(); }
    let before = pool;
    assert_eq!(pool.reserve(), Err(BUSY));
    assert_eq!(pool, before);
    assert_eq!(pool.running(), 2);
}

#[test]
fn a_reserved_row_cannot_be_taken_twice_and_a_failed_open_gives_it_back() {
    let mut pool = Pool::<1>::new();
    assert_eq!(pool.reserve(), Ok((0, false)));
    assert_eq!(pool.reserve(), Err(BUSY));
    assert_eq!(pool.close(0), RETRY);
    assert_eq!(pool.loaded(0, 4), Err(INVALID));
    pool.abandon(0, true).unwrap();
    assert_eq!(pool.abandon(0, true), Err(INVALID));
    assert_eq!(pool.reserve(), Ok((0, true)));
}

#[test]
fn close_waits_for_the_run_to_end_and_every_holder_to_let_go() {
    let mut pool = Pool::<2>::new();
    let (row, _) = pool.reserve().unwrap();
    pool.opened(row).unwrap();
    assert_eq!(pool.loaded(row, 0), Err(INVALID));
    pool.loaded(row, 9).unwrap();
    assert_eq!(pool.loaded(row, 9), Err(INVALID));
    assert_eq!(pool.close(row), BUSY);
    assert_eq!(pool.ended(row, 8, 31), Err(INVALID));
    pool.ended(row, 9, 31).unwrap();
    assert_eq!(pool.ended(row, 9, 31), Err(INVALID));
    assert_eq!(pool.close(row), RETRY);
    assert_eq!(pool.released(row, 8, 31), Err(INVALID));
    assert_eq!(pool.released(row, 9, 1 | 2 | 64), Ok(28));
    assert_eq!(pool.close(row), RETRY);
    assert_eq!(pool.released(row, 9, 28), Ok(0));
    assert_eq!(pool.close(row), OK);
    assert_eq!(pool.close(row), INVALID);
    assert_eq!(pool.close(1), INVALID);
    assert_eq!(pool.close(2), INVALID);
    assert_eq!(pool.released(row, 9, 1), Err(INVALID));
}

#[test]
fn list_walks_every_row_once() {
    let mut pool = Pool::<5>::new();
    for task in [11, 12, 13] { let (row, _) = pool.reserve().unwrap(); pool.opened(row).unwrap(); pool.loaded(row, task).unwrap(); }
    pool.ended(1, 12, 4).unwrap();
    pool.reserve().unwrap();
    let (first, next) = pool.list::<3>(0).unwrap();
    assert_eq!(first, [Some((0, 11, 1)), Some((1, 12, 2)), Some((2, 13, 1))]);
    assert_eq!(next, 3);
    let (second, next) = pool.list::<3>(next).unwrap();
    assert_eq!(second, [Some((3, 0, 0)), Some((4, 0, 0)), None]);
    pool.opened(3).unwrap();
    assert_eq!(pool.list::<3>(3).unwrap().0[0], Some((3, 0, 3)));
    // An opened row that never ran is given back as a used one.
    assert_eq!(pool.close(3), OK);
    assert_eq!(pool.row(3), Some(Row::Free { used: true }));
    assert_eq!(next, 5);
    assert_eq!(pool.list::<3>(5), Ok(([None; 3], 5)));
    assert_eq!(pool.list::<3>(6), Err(INVALID));
}
