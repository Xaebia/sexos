// SPDX-License-Identifier: GPL-3.0-only
//! Standalone host verification suite for Prism's pure state machines:
//! - `DirtyRect` union, clamping, overflow safety, and bar/page separation
//! - `PointerCoalescer` burst Move/Wheel coalescing, Wheel coordinate translation,
//!   exact ordering before Down/Up, and leave-on-transition `last_over` tracking
//! - O(log N) exact LRU cache eviction via `BTreeMap<(u64, u64), String>`
//!
//! Run on host with:
//!   rustc --edition=2021 --test apps/prism/tests/prism_host_tests.rs -o /tmp/amok-m4/prism_host_tests && /tmp/amok-m4/prism_host_tests

use std::collections::{BTreeMap, HashMap};

const BAR: i32 = 78;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DirtyRect {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

impl DirtyRect {
    const EMPTY: Self = Self { x: 0, y: 0, w: 0, h: 0 };
    fn is_empty(&self) -> bool { self.w <= 0 || self.h <= 0 }
    fn clear(&mut self) { *self = Self::EMPTY; }
    fn mark_full(&mut self, max_w: i32, max_h: i32) {
        if max_w > 0 && max_h > 0 { *self = Self { x: 0, y: 0, w: max_w, h: max_h }; } else { self.clear(); }
    }
    fn is_full(&self, max_w: i32, max_h: i32) -> bool {
        max_w > 0 && max_h > 0 && self.x == 0 && self.y == 0 && self.w == max_w && self.h == max_h
    }
    fn clamped(&self, max_w: i32, max_h: i32) -> Self {
        let mut out = Self::EMPTY;
        if !self.is_empty() { out.union_clamped(self.x, self.y, self.w, self.h, max_w, max_h); }
        out
    }
    fn union_clamped(&mut self, x: i32, y: i32, w: i32, h: i32, max_w: i32, max_h: i32) {
        if w <= 0 || h <= 0 || max_w <= 0 || max_h <= 0 { return; }
        let x0 = (x as i64).clamp(0, max_w as i64) as i32;
        let y0 = (y as i64).clamp(0, max_h as i64) as i32;
        let x1 = (x as i64 + w as i64).clamp(0, max_w as i64) as i32;
        let y1 = (y as i64 + h as i64).clamp(0, max_h as i64) as i32;
        if x1 <= x0 || y1 <= y0 { return; }
        if self.is_empty() {
            *self = Self { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
        } else {
            let nx0 = self.x.min(x0);
            let ny0 = self.y.min(y0);
            let nx1 = (self.x + self.w).max(x1);
            let ny1 = (self.y + self.h).max(y1);
            *self = Self { x: nx0, y: ny0, w: nx1 - nx0, h: ny1 - ny0 };
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part { Bar, Page }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PointerAction {
    Move { part: Part, x: i32, py: i32, button: i32, mods: i32 },
    Leave { part: Part, mods: i32 },
    Wheel { part: Part, x: i32, py: i32, steps: i32, mods: i32 },
}

#[derive(Default)]
struct PointerCoalescer {
    last_over: Option<Part>,
    pending_move: Option<(Part, i32, i32, i32, i32, bool)>,
    pending_wheel: Option<(Part, i32, i32, i32, i32)>,
}

impl PointerCoalescer {
    fn flush_move(&mut self, emit: &mut impl FnMut(PointerAction)) {
        if let Some((part, x, py, button, mods, is_held)) = self.pending_move.take() {
            if !is_held {
                if let Some(prev) = self.last_over {
                    if prev != part {
                        emit(PointerAction::Leave { part: prev, mods });
                    }
                }
            }
            emit(PointerAction::Move { part, x, py, button, mods });
            self.last_over = Some(part);
        }
    }

    fn flush_wheel(&mut self, emit: &mut impl FnMut(PointerAction)) {
        if let Some((part, x, py, steps, mods)) = self.pending_wheel.take() {
            if steps != 0 {
                emit(PointerAction::Wheel { part, x, py, steps, mods });
            }
        }
    }

    fn flush_all(&mut self, emit: &mut impl FnMut(PointerAction)) {
        self.flush_move(emit);
        self.flush_wheel(emit);
    }

    fn push_move(
        &mut self,
        part: Part,
        x: i32,
        py: i32,
        button: i32,
        mods: i32,
        is_held: bool,
        emit: &mut impl FnMut(PointerAction),
    ) {
        self.flush_wheel(emit);
        self.pending_move = Some((part, x, py, button, mods, is_held));
    }

    fn push_wheel(
        &mut self,
        part: Part,
        x: i32,
        py: i32,
        steps: i32,
        mods: i32,
        emit: &mut impl FnMut(PointerAction),
    ) {
        self.flush_move(emit);
        if let Some((wp, wx, wpy, ref mut wsteps, wm)) = self.pending_wheel {
            if wp == part && wx == x && wpy == py && wm == mods {
                *wsteps = wsteps.saturating_add(steps);
                return;
            }
        }
        self.flush_wheel(emit);
        self.pending_wheel = Some((part, x, py, steps, mods));
    }

    fn before_button(
        &mut self,
        part: Part,
        mods: i32,
        is_held: bool,
        emit: &mut impl FnMut(PointerAction),
    ) {
        self.flush_all(emit);
        if !is_held {
            if let Some(prev) = self.last_over {
                if prev != part {
                    emit(PointerAction::Leave { part: prev, mods });
                }
            }
        }
        self.last_over = Some(part);
    }

    fn on_leave(&mut self, mods: i32, emit: &mut impl FnMut(PointerAction)) {
        self.flush_wheel(emit);
        self.pending_move = None;
        if let Some(prev) = self.last_over.take() {
            emit(PointerAction::Leave { part: prev, mods });
        }
    }
}

#[derive(Clone, Debug)]
struct Meta {
    size: u64,
    used: u64,
    lru_seq: u64,
}

struct LruModel {
    index: HashMap<String, Meta>,
    lru: BTreeMap<(u64, u64), String>,
    next_seq: u64,
    bytes: u64,
    max_entries: usize,
    max_bytes: u64,
}

impl LruModel {
    fn new(max_entries: usize, max_bytes: u64) -> Self {
        Self { index: HashMap::new(), lru: BTreeMap::new(), next_seq: 1, bytes: 0, max_entries, max_bytes }
    }

    fn insert(&mut self, url: &str, size: u64, now: u64) -> Vec<String> {
        self.remove(url);
        let mut evicted = Vec::new();
        while self.index.len() >= self.max_entries || self.bytes + size > self.max_bytes {
            let Some((_, oldest)) = self.lru.pop_first() else { break };
            if let Some(meta) = self.index.remove(&oldest) {
                self.bytes = self.bytes.saturating_sub(meta.size);
                evicted.push(oldest);
            }
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.bytes += size;
        self.lru.insert((now, seq), url.to_string());
        self.index.insert(url.to_string(), Meta { size, used: now, lru_seq: seq });
        evicted
    }

    fn touch(&mut self, url: &str, now: u64) -> bool {
        let Some(meta) = self.index.get_mut(url) else { return false };
        self.lru.remove(&(meta.used, meta.lru_seq));
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        meta.used = now;
        meta.lru_seq = seq;
        self.lru.insert((now, seq), url.to_string());
        true
    }

    fn remove(&mut self, url: &str) {
        if let Some(meta) = self.index.remove(url) {
            self.lru.remove(&(meta.used, meta.lru_seq));
            self.bytes = self.bytes.saturating_sub(meta.size);
        }
    }
}

#[test]
fn dirty_rect_union_clamp_and_overflow() {
    let mut r = DirtyRect::EMPTY;
    assert!(r.is_empty());
    // Completely outside or degenerate rects stay empty.
    r.union_clamped(-50, -50, 20, 20, 1280, 720);
    r.union_clamped(1280, 0, 10, 10, 1280, 720);
    r.union_clamped(10, 10, 0, 50, 1280, 720);
    assert!(r.is_empty());

    // Partial clip on left/top edge.
    r.union_clamped(-10, -5, 30, 25, 1280, 720);
    assert_eq!(r, DirtyRect { x: 0, y: 0, w: 20, h: 20 });

    // Union with second disjoint rect.
    r.union_clamped(100, 50, 40, 60, 1280, 720);
    assert_eq!(r, DirtyRect { x: 0, y: 0, w: 140, h: 110 });
    assert!(!r.is_full(1280, 720));

    // Giant i32 coordinates must clamp safely without overflow.
    r.union_clamped(1200, 700, i32::MAX, i32::MAX, 1280, 720);
    assert_eq!(r, DirtyRect { x: 0, y: 0, w: 1280, h: 720 });
    assert!(r.is_full(1280, 720));

    // Shrinking bounds clamps cleanly.
    assert_eq!(r.clamped(640, 360), DirtyRect { x: 0, y: 0, w: 640, h: 360 });

    // mark_full & clear invariants (resize / tab-switch invalidation).
    r.clear();
    assert!(r.is_empty());
    r.mark_full(1280, BAR);
    assert!(r.is_full(1280, BAR));
    r.mark_full(0, BAR);
    assert!(r.is_empty());
}

#[test]
fn pointer_coalescer_eliminates_redundant_leaves_and_coalesces_bursts() {
    let mut c = PointerCoalescer::default();
    let mut log = Vec::new();

    // 10 consecutive moves inside Page: must emit ONE Move and ZERO Leave events.
    for i in 0..10 {
        c.push_move(Part::Page, 100 + i, 200 + i - BAR, -1, 0, false, &mut |a| log.push(a));
    }
    c.flush_all(&mut |a| log.push(a));
    assert_eq!(log, vec![
        PointerAction::Move { part: Part::Page, x: 109, py: 209 - BAR, button: -1, mods: 0 },
    ]);

    // Another move still in Page: STILL zero Leave events!
    log.clear();
    c.push_move(Part::Page, 120, 220 - BAR, -1, 0, false, &mut |a| log.push(a));
    c.flush_all(&mut |a| log.push(a));
    assert_eq!(log, vec![
        PointerAction::Move { part: Part::Page, x: 120, py: 220 - BAR, button: -1, mods: 0 },
    ]);

    // Cross into Bar: emits exactly ONE Leave(Page) followed by ONE Move(Bar).
    log.clear();
    c.push_move(Part::Bar, 50, 20, -1, 0, false, &mut |a| log.push(a));
    c.push_move(Part::Bar, 60, 25, -1, 0, false, &mut |a| log.push(a));
    c.flush_all(&mut |a| log.push(a));
    assert_eq!(log, vec![
        PointerAction::Leave { part: Part::Page, mods: 0 },
        PointerAction::Move { part: Part::Bar, x: 60, py: 25, button: -1, mods: 0 },
    ]);

    // Window leave only notifies Bar (the currently hovered part).
    log.clear();
    c.on_leave(0, &mut |a| log.push(a));
    assert_eq!(log, vec![PointerAction::Leave { part: Part::Bar, mods: 0 }]);
    assert_eq!(c.last_over, None);
}

#[test]
fn pointer_coalescer_preserves_click_order_and_wheel_coords() {
    let mut c = PointerCoalescer::default();
    let mut log = Vec::new();

    // Wheel before any prior Move uses the Wheel event's exact (x, y - BAR), NOT stale (0, -78).
    let (wx, wy) = (320, 400);
    c.push_wheel(Part::Page, wx, wy - BAR, -1, 0, &mut |a| log.push(a));
    c.push_wheel(Part::Page, wx, wy - BAR, -2, 0, &mut |a| log.push(a));
    c.push_wheel(Part::Page, wx, wy - BAR, -1, 0, &mut |a| log.push(a));
    c.flush_all(&mut |a| log.push(a));
    assert_eq!(log, vec![
        PointerAction::Wheel { part: Part::Page, x: 320, py: 322, steps: -4, mods: 0 },
    ]);

    // Move burst followed immediately by Down must flush the final Move BEFORE Down.
    log.clear();
    c.push_move(Part::Page, 10, 100 - BAR, -1, 0, false, &mut |a| log.push(a));
    c.push_move(Part::Page, 42, 150 - BAR, -1, 0, false, &mut |a| log.push(a));
    c.before_button(Part::Page, 0, false, &mut |a| log.push(a));
    assert_eq!(log, vec![
        PointerAction::Move { part: Part::Page, x: 42, py: 72, button: -1, mods: 0 },
    ]);

    // Opposing wheel ticks in the same burst cancel out cleanly to zero actions.
    log.clear();
    c.push_wheel(Part::Page, 42, 72, 2, 0, &mut |a| log.push(a));
    c.push_wheel(Part::Page, 42, 72, -2, 0, &mut |a| log.push(a));
    c.flush_all(&mut |a| log.push(a));
    assert!(log.is_empty());
}

#[test]
fn cache_lru_exact_order_and_scale() {
    let mut cache = LruModel::new(3, 1000);
    assert!(cache.insert("a", 100, 10).is_empty());
    assert!(cache.insert("b", 100, 10).is_empty());
    assert!(cache.insert("c", 100, 10).is_empty());
    // Touch "a" within the SAME second: sub-second seq puts "a" newest, so "b" is oldest!
    assert!(cache.touch("a", 10));
    let ev = cache.insert("d", 100, 10);
    assert_eq!(ev, vec!["b".to_string()]);
    assert_eq!(cache.index.len(), cache.lru.len());

    // Byte-cap multi-eviction removes "c" then "a" (since "a" was touched before "d").
    let ev2 = cache.insert("big", 850, 11);
    assert_eq!(ev2, vec!["c".to_string(), "a".to_string()]);
    assert_eq!(cache.bytes, 950);
    assert_eq!(cache.index.len(), 2);
    assert_eq!(cache.lru.len(), 2);

    // Scale test: 4096 entries + bulk eviction must maintain strict map/tree parity.
    let mut big = LruModel::new(4096, 4096 * 1024);
    for i in 0..4096u64 {
        big.insert(&format!("https://example.org/{i}"), 1024, 1000 + i);
    }
    assert_eq!(big.index.len(), 4096);
    assert_eq!(big.lru.len(), 4096);
    // Touch entry 0 so entry 1 becomes the oldest.
    assert!(big.touch("https://example.org/0", 9999));
    let evicted = big.insert("https://example.org/giant", 100 * 1024, 10000);
    assert_eq!(evicted.len(), 100);
    assert_eq!(evicted[0], "https://example.org/1");
    assert_eq!(evicted[99], "https://example.org/100");
    assert!(big.index.contains_key("https://example.org/0"));
    assert_eq!(big.index.len(), big.lru.len());
}
