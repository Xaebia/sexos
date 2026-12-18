// SPDX-License-Identifier: GPL-3.0-only
//! Host test of the program row pool rules.
#[path = "../crates/sex-program-rules/src/program_pool.rs"]
mod program_pool;
use program_pool::*;
#[path = "../crates/sex-pdx/src/program_pool.rs"]
mod wire;

const NEW: Facts = Facts { open: false, started: false, preparing: false, released: false, alive: false };

#[test]
fn a_row_state_follows_the_kernel_facts() {
    assert_eq!(NEW.state(), FREE);
    assert_eq!(Facts { open: true, ..NEW }.state(), OPEN);
    let run = Facts { started: true, alive: true, ..NEW };
    assert_eq!(run.state(), RUNNING);
    let ended = Facts { alive: false, ..run };
    assert_eq!(ended.state(), ENDING);
    let released = Facts { released: true, ..ended };
    assert_eq!(released.state(), FREE);
    // A row taken again reads open, and its next run reads running while holders forget the old one.
    assert_eq!(Facts { open: true, ..released }.state(), OPEN);
    assert_eq!(Facts { preparing: true, released: false, ..released }.state(), RUNNING);
}

#[test]
fn open_takes_only_free_rows_and_a_first_run_waits_for_the_row_before() {
    assert_eq!(NEW.take(true), Ok(()));
    assert_eq!(NEW.take(false), Err(RETRY));
    let released = Facts { started: true, released: true, ..NEW };
    assert_eq!(released.take(false), Ok(()));
    for used in [Facts { open: true, ..NEW }, Facts { started: true, alive: true, ..NEW }, Facts { started: true, ..NEW }, Facts { preparing: true, ..released }] {
        assert_eq!(used.take(true), Err(BUSY));
    }
}

#[test]
fn close_gives_back_an_open_row_and_never_a_held_one() {
    assert_eq!(Facts { open: true, ..NEW }.close(), OK);
    assert_eq!(Facts { open: true, started: true, released: true, ..NEW }.close(), OK);
    assert_eq!(NEW.close(), OK);
    assert_eq!(Facts { started: true, alive: true, ..NEW }.close(), BUSY);
    assert_eq!(Facts { started: true, ..NEW }.close(), RETRY);
    assert_eq!(Facts { started: true, preparing: true, ..NEW }.close(), BUSY);
}

fn seen(row: usize, facts: Facts, follows: bool, task: u32) -> Option<Seen> {
    Some(Seen { facts, follows, target: wire::TARGETS[row], task })
}
const RUN: Facts = Facts { started: true, alive: true, ..NEW };

#[test]
fn the_call_numbers_are_the_wire_numbers() {
    assert_eq!((CALL_OPEN, CALL_CLOSE, CALL_LIST, LIST_ENTRIES), (wire::OPEN, wire::CLOSE, wire::LIST, wire::LIST_ENTRIES));
    assert_eq!((OK, INVALID, RETRY, BUSY), (wire::OK, wire::INVALID, wire::RETRY, wire::BUSY));
    assert_eq!([FREE, RUNNING, ENDING, OPEN], [wire::State::Free as u8, wire::State::Running as u8, wire::State::Ending as u8, wire::State::Open as u8]);
}

#[test]
fn open_answers_the_lowest_row_that_may_be_taken() {
    // Row 0 runs, row 1 was released, rows 2 and 3 never ran; row 3 must wait for row 2.
    let rows = [seen(0, RUN, true, 70), seen(1, Facts { started: true, released: true, ..NEW }, true, 71), seen(2, NEW, true, 0), seen(3, NEW, false, 0)];
    let (reply, change) = serve(CALL_OPEN, 0, &rows).unwrap();
    assert_eq!(wire::opened([reply[1], reply[2]]), Some(wire::Opened { row: 1, target: wire::TARGETS[1] }));
    assert_eq!(change, Some((1, true)));
    assert_eq!(serve(CALL_OPEN, 1, &rows), Err(INVALID));
    // Only a row that waits for the one before it is left: waiting helps.
    let waiting = [seen(0, RUN, true, 70), seen(1, Facts { open: true, ..NEW }, true, 0), seen(2, NEW, false, 0), None];
    assert_eq!(serve(CALL_OPEN, 0, &waiting), Err(RETRY));
    let full = [seen(0, RUN, true, 70), seen(1, Facts { started: true, ..NEW }, true, 71), None, None];
    assert_eq!(serve(CALL_OPEN, 0, &full), Err(BUSY));
}

#[test]
fn close_changes_only_a_row_that_may_be_given_back() {
    let rows = [seen(0, RUN, true, 70), seen(1, Facts { open: true, ..NEW }, true, 0), seen(2, Facts { started: true, ..NEW }, true, 72), None];
    assert_eq!(serve(CALL_CLOSE, 1, &rows), Ok(([0; 5], Some((1, false)))));
    assert_eq!(serve(CALL_CLOSE, 0, &rows), Err(BUSY));
    assert_eq!(serve(CALL_CLOSE, 2, &rows), Err(RETRY));
    for word in [3, 4, u64::MAX] { assert_eq!(serve(CALL_CLOSE, word, &rows), Err(INVALID)); }
    assert_eq!(serve(15, 0, &rows), Err(INVALID));
    assert_eq!(serve(19, 0, &rows), Err(INVALID));
}

#[test]
fn list_answers_decode_as_wire_entries() {
    let mut rows = [None; wire::ROWS];
    rows[0] = seen(0, RUN, true, 0x4000_0007);
    rows[1] = seen(1, Facts { open: true, ..NEW }, true, 9);
    rows[2] = seen(2, Facts { started: true, ..NEW }, true, 0x4000_0008);
    rows[4] = seen(4, NEW, false, 3);
    let (reply, change) = serve(CALL_LIST, 0, &rows).unwrap();
    assert_eq!(change, None);
    let (entries, next) = wire::list_decode([reply[1], reply[2], reply[3], reply[4]]).unwrap();
    assert_eq!(next, 3);
    let entry = |row: u8, task, state| Some(wire::Entry { row, target: wire::TARGETS[row as usize] as u16, task, state });
    assert_eq!(entries, [entry(0, 0x4000_0007, wire::State::Running), entry(1, 0, wire::State::Open), entry(2, 0x4000_0008, wire::State::Ending)]);
    // A missing row is skipped; the cursor ends at ROWS.
    let (reply, _) = serve(CALL_LIST, 3, &rows).unwrap();
    let (entries, next) = wire::list_decode([reply[1], reply[2], reply[3], reply[4]]).unwrap();
    assert_eq!((entries, next), ([entry(4, 0, wire::State::Free), None, None], wire::ROWS));
    assert_eq!(serve(CALL_LIST, wire::ROWS as u64, &rows).unwrap().0, [0, 0, 0, 0, wire::ROWS as u64]);
    assert_eq!(serve(CALL_LIST, wire::ROWS as u64 + 1, &rows), Err(INVALID));
}
