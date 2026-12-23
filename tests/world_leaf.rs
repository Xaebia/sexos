// SPDX-License-Identifier: GPL-3.0-only
//! The page rules of a forked program record, run as `kernel/src/world_snapshot.rs` runs
//! them, against two plain byte arrays that never share anything.
#[path = "../crates/sex-kernel-rules/src/world_leaf.rs"]
mod rules;
use rules::*;

const PAGES: usize = 6;
const READ_ONLY: usize = 0;
struct Record { memory: Vec<u64>, pool: Vec<u64>, live: [u64; PAGES], parked: Option<[u64; PAGES]> }

impl Record {
    fn new() -> Self {
        let frames = 2 * PAGES as u64;
        let mut r = Record { memory: vec![0; frames as usize + 1], pool: (1..=frames).collect(), live: [0; PAGES], parked: None };
        // The last page stays unmapped, as a window's guard page is.
        for page in 0..PAGES - 1 {
            let writable = if page == READ_ONLY { 0 } else { WRITE };
            r.live[page] = r.pool.pop().unwrap() << 12 | writable | 5;
        }
        r
    }
    fn give(pool: &mut Vec<u64>, frame: u64) {
        assert!(!pool.contains(&(frame >> 12)), "frame freed twice");
        pool.push(frame >> 12);
    }
    fn write(&mut self, page: usize, value: u64) -> bool {
        let entry = self.live[page];
        if entry & WRITE == 0 {
            if entry & COW == 0 { return false; }
            let mut frame = entry & FRAME;
            if self.parked.is_some_and(|p| shared(entry, p[page])) {
                let copy = self.pool.pop().expect("a window never needs more than two frames a page");
                self.memory[copy as usize] = self.memory[(frame >> 12) as usize];
                frame = copy << 12;
            }
            self.live[page] = own(entry, frame);
        }
        assert_eq!(self.live[page] & (WRITE | COW | 5), WRITE | 5);
        self.memory[((self.live[page] & FRAME) >> 12) as usize] = value;
        true
    }
    fn fork(&mut self) { self.live = self.live.map(arm); self.parked = Some(self.live); }
    fn switch(&mut self) { std::mem::swap(&mut self.live, self.parked.as_mut().unwrap()); }
    fn restore(&mut self) {
        let parked = self.parked.unwrap();
        for page in 0..PAGES {
            if let Some(f) = orphan(self.live[page], parked[page]) { Self::give(&mut self.pool, f); }
        }
        self.live = parked;
    }
    fn release(&mut self) {
        let parked = self.parked.take().unwrap();
        for page in 0..PAGES {
            if let Some(f) = orphan(parked[page], self.live[page]) { Self::give(&mut self.pool, f); }
            self.live[page] = own(self.live[page], self.live[page]);
        }
    }
    fn contents(&self, world: &[u64; PAGES]) -> [u64; PAGES] { world.map(|e| self.memory[((e & FRAME) >> 12) as usize]) }
}

#[test]
fn two_worlds_never_see_each_other_and_every_frame_comes_back() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |n: u64| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed % n };
    let (mut r, mut live, mut parked, mut switched) = (Record::new(), [0u64; PAGES], [0u64; PAGES], false);
    let idle = r.pool.len();
    for step in 1..200_000u64 {
        match (next(12), r.parked.is_some()) {
            (0, false) => { r.fork(); parked = live; switched = false; }
            (0, true) => { r.release(); assert_eq!(r.pool.len(), idle); }
            (1, true) => { r.switch(); std::mem::swap(&mut live, &mut parked); switched = true; }
            // The kernel refuses RESTORE after a FORK: the parked world may own pages then.
            (2, true) if !switched => { r.restore(); live = parked; assert_eq!(r.pool.len(), idle); }
            _ => {
                let page = next(PAGES as u64) as usize;
                let wrote = r.write(page, step);
                assert_eq!(wrote, page != READ_ONLY && page != PAGES - 1);
                if wrote { live[page] = step; }
            }
        }
        assert_eq!(r.contents(&r.live), live);
        if let Some(p) = &r.parked { assert_eq!(r.contents(p), parked); }
    }
}

#[test]
fn a_page_only_one_world_still_names_is_not_copied_again() {
    let mut r = Record::new();
    r.fork();
    assert!(r.write(1, 7));
    r.switch();
    let free = r.pool.len();
    assert!(r.write(1, 8));
    assert_eq!(r.pool.len(), free);
}
