// SPDX-License-Identifier: GPL-3.0-only
//! Host test of a program run's first-touch memory rules.
extern crate alloc;
/// The one type the rules borrow from `app_resource_state` (same fields).
mod app_resource_state {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PrivatePage { pub va: u64, pub leaf: u64, pub expected: u64 }
}
#[path = "../crates/sex-program-rules/src/lazy.rs"]
mod lazy;
use app_resource_state::PrivatePage;
use lazy::*;

const TOP: u64 = 0x4000_0000;
/// A 1,024-page window: 100 pages of image and heap, a 16-page stack.
fn room(lazy: usize) -> Room { Room::of(TOP, 1024, 100, 16, lazy) }

#[test]
fn reserve_grows_downward_and_stays_contiguous() {
    let first = room(0).reserve(8).unwrap();
    assert_eq!(first, 8);
    assert_eq!(room(first).base(first), TOP - (16 + 1 + 8) * 4096);
    let second = room(first).reserve(4).unwrap();
    // The second range ends exactly where the first began.
    assert_eq!(room(second).base(second) + 4 * 4096, room(first).base(first));
}

#[test]
fn reserve_never_meets_the_heap_or_wraps() {
    let free = 1024 - 100 - 16 - 1;
    assert_eq!(room(0).reserve(free as u64), Ok(free));
    assert_eq!(room(0).reserve(free as u64 + 1), Err(FULL));
    assert_eq!(room(free).reserve(1), Err(FULL));
    assert_eq!(room(0).reserve(0), Err(INVALID));
    assert_eq!(room(1).reserve(u64::MAX), Err(FULL));
}

#[test]
fn touch_tells_stack_reserved_guard_and_the_rest_apart() {
    let r = room(8);
    assert_eq!(r.touch(TOP - 8), Some(true));
    assert_eq!(r.touch(TOP - 16 * 4096), Some(true));
    assert_eq!(r.touch(TOP - 17 * 4096 + 5), Some(false));
    assert_eq!(r.touch(TOP - 18 * 4096), Some(true));
    assert_eq!(r.touch(r.base(8)), Some(true));
    assert_eq!(r.touch(r.base(8) - 1), None);
    assert_eq!(r.touch(TOP), None);
    // With nothing reserved only the stack answers.
    assert_eq!(room(0).touch(TOP - 18 * 4096), None);
}

#[test]
fn decommit_span_must_lie_inside_the_reservation() {
    let r = room(8);
    let base = r.base(8);
    assert_eq!(r.span(base, 8), Ok((base, base + 8 * 4096)));
    assert_eq!(r.span(base + 4096, 2), Ok((base + 4096, base + 3 * 4096)));
    assert_eq!(r.span(base, 9), Err(INVALID)); // would take the guard page
    assert_eq!(r.span(base - 4096, 1), Err(INVALID));
    assert_eq!(r.span(base + 1, 1), Err(INVALID));
    assert_eq!(r.span(base, 0), Err(INVALID));
    assert_eq!(r.span(base, u64::MAX), Err(INVALID));
    assert_eq!(room(0).span(TOP - 17 * 4096, 1), Err(INVALID));
}

#[test]
fn decommit_clears_every_leaf_then_flushes_once_then_gives() {
    let page = |n: u64| PrivatePage { va: 0x1000 * n, leaf: 0x9000 + n, expected: 0x100 * n };
    let mut pages = alloc::vec![page(1), page(2), page(3), page(4)];
    let log = core::cell::RefCell::new(alloc::vec::Vec::new());
    let gone = decommit(&mut pages, (0x2000, 0x4000),
        |leaf| log.borrow_mut().push(("clear", leaf)), || log.borrow_mut().push(("flush", 0)),
        |frame| log.borrow_mut().push(("give", frame)));
    assert_eq!(gone, 2);
    assert_eq!(*log.borrow(), [("clear", 0x9002), ("clear", 0x9003), ("flush", 0), ("give", 0x200), ("give", 0x300)]);
    assert_eq!(pages, [page(1), page(4)]);
    // Nothing touched in the range: no flush, nothing given.
    log.borrow_mut().clear();
    assert_eq!(decommit(&mut pages, (0x2000, 0x4000), |_| panic!(), || panic!(), |_| panic!()), 0);
}
