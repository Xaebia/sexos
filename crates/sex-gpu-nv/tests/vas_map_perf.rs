// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Micro-benchmarks and differential correctness tests for `sex_gpu_nv::vas_map`.

use core::hint::black_box;
use std::time::Instant;

use sex_gpu_nv::{
    gr_vm,
    program_slot::ProgramSlot,
    program_vram::ProgramVram,
    vas_map::{
        valid_va_range, DynamicVas, PageTablePool, Pin, PinTable, UnpinError, LEGACY_BIND_START,
        MAX_MAPPINGS, MAX_PINS, MAX_PIN_PAGES, MAX_SPARSE, PAGE, VA_OWN_START, VA_REPLAY_START,
        VA_USABLE_END, VA_USABLE_START,
    },
    Clock, Mmio,
};

const LOCAL_BASE: u64 = 0x1000_0000;
const POOL_BASE: u64 = 0x2000_0000;
const POOL_BYTES: u64 = 0x0040_0000; // 4 MiB

/// Flat-backed VRAM MMIO simulator matching `vas_map::tests::FakeMmio` semantics
/// without `BTreeMap` allocation noise during micro-benchmarks.
#[derive(Clone, PartialEq, Eq)]
struct FlatMmio {
    selector: u32,
    selector_writes: usize,
    tlb_flushes: u32,
    local_vram: Vec<u32>,
    pool_vram: Vec<u32>,
}

impl FlatMmio {
    fn new() -> Self {
        let local_words = (gr_vm::TABLE_PAGES as usize) * (PAGE as usize / 4);
        let pool_words = (POOL_BYTES as usize) / 4;
        Self {
            selector: 0,
            selector_writes: 0,
            tlb_flushes: 0,
            local_vram: vec![0; local_words],
            pool_vram: vec![0; pool_words],
        }
    }

    #[inline]
    fn slot_mut(&mut self, addr: u64) -> Option<&mut u32> {
        let local_end = LOCAL_BASE + gr_vm::TABLE_PAGES as u64 * PAGE;
        let pool_end = POOL_BASE + POOL_BYTES;
        if (LOCAL_BASE..local_end).contains(&addr) {
            Some(&mut self.local_vram[((addr - LOCAL_BASE) / 4) as usize])
        } else if (POOL_BASE..pool_end).contains(&addr) {
            Some(&mut self.pool_vram[((addr - POOL_BASE) / 4) as usize])
        } else {
            None
        }
    }

    #[inline]
    fn read32(&self, addr: u64) -> u32 {
        let local_end = LOCAL_BASE + gr_vm::TABLE_PAGES as u64 * PAGE;
        let pool_end = POOL_BASE + POOL_BYTES;
        if (LOCAL_BASE..local_end).contains(&addr) {
            self.local_vram[((addr - LOCAL_BASE) / 4) as usize]
        } else if (POOL_BASE..pool_end).contains(&addr) {
            self.pool_vram[((addr - POOL_BASE) / 4) as usize]
        } else {
            0
        }
    }
}

impl Mmio for FlatMmio {
    #[inline]
    fn read(&mut self, offset: u32) -> u32 {
        match offset {
            0x001700 => self.selector,
            0x700000..0x800000 => {
                let addr = (u64::from(self.selector & 0x00ff_ffff) << 16)
                    + u64::from(offset - 0x700000);
                self.read32(addr)
            }
            0x100c80 | 0x100cb8 | 0x100cbc => 0,
            _ => 0,
        }
    }

    #[inline]
    fn write(&mut self, offset: u32, value: u32) {
        match offset {
            0x001700 => {
                self.selector = value;
                self.selector_writes += 1;
            }
            0x700000..0x800000 => {
                let addr = (u64::from(self.selector & 0x00ff_ffff) << 16)
                    + u64::from(offset - 0x700000);
                if let Some(slot) = self.slot_mut(addr) {
                    *slot = value;
                }
            }
            0x100cbc => self.tlb_flushes += 1,
            _ => {}
        }
    }
}

struct FakeClock(u64);
impl Clock for FakeClock {
    fn delay_us(&mut self, us: u32) {
        self.0 += u64::from(us);
    }
}

fn summarize_us(name: &str, samples_ns: &mut [u128]) {
    samples_ns.sort_unstable();
    let n = samples_ns.len();
    let min = samples_ns[0] as f64 / 1_000.0;
    let p50 = samples_ns[n / 2] as f64 / 1_000.0;
    let p99 = samples_ns[(n * 99) / 100] as f64 / 1_000.0;
    eprintln!("BENCH {name}: min={min:.2} us  p50={p50:.2} us  p99={p99:.2} us  (n={n})");
}

// =============================================================================
// Simple reference oracle matching original `PinTable` linear-scan semantics
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RefMapping {
    caller: u32,
    start: u64,
    end: u64,
    object: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RefSparse {
    caller: u32,
    start: u64,
    end: u64,
}

struct RefPinTable {
    pins: Vec<Pin>,
    mappings: Vec<RefMapping>,
    sparse: Vec<RefSparse>,
    next_object: u64,
}

impl RefPinTable {
    fn new() -> Self {
        Self {
            pins: Vec::new(),
            mappings: Vec::new(),
            sparse: Vec::new(),
            next_object: 1,
        }
    }

    fn get(&self, object: u64) -> Option<Pin> {
        self.pins.iter().copied().find(|p| p.object == object)
    }

    fn pin_count(&self) -> usize {
        self.pins.len()
    }

    fn caller_pin_count(&self, caller: u32) -> usize {
        self.pins.iter().filter(|p| p.caller == caller).count()
    }

    fn insert_with_kind(
        &mut self,
        caller: u32,
        address: u64,
        device_address: u64,
        pages: u64,
        is_vram: bool,
    ) -> Option<u64> {
        if pages == 0 || pages > MAX_PIN_PAGES || self.pins.len() >= MAX_PINS {
            return None;
        }
        let object = self.next_object;
        self.next_object = self.next_object.checked_add(1)?;
        self.pins.push(Pin {
            caller,
            object,
            device_address,
            pages,
            bound_pages: 0,
            is_vram,
            address,
        });
        Some(object)
    }

    fn remove_if_unbound(&mut self, object: u64) -> Result<Pin, UnpinError> {
        let idx = self
            .pins
            .iter()
            .position(|p| p.object == object)
            .ok_or(UnpinError::Stale)?;
        if self.pins[idx].bound_pages != 0 {
            return Err(UnpinError::Busy);
        }
        Ok(self.pins.remove(idx))
    }

    fn force_remove(&mut self, object: u64) -> Option<Pin> {
        let idx = self.pins.iter().position(|p| p.object == object)?;
        Some(self.pins.remove(idx))
    }

    fn adjust_bound(&mut self, object: u64, delta: i64) {
        if let Some(pin) = self.pins.iter_mut().find(|p| p.object == object) {
            if delta >= 0 {
                pin.bound_pages = pin.bound_pages.saturating_add(delta as u64);
            } else {
                pin.bound_pages = pin.bound_pages.saturating_sub(delta.unsigned_abs());
            }
        }
    }

    fn is_mapped(&self, page: u64) -> bool {
        self.mappings.iter().any(|m| page >= m.start && page < m.end)
    }

    fn is_sparse(&self, page: u64) -> bool {
        self.sparse.iter().any(|s| page >= s.start && page < s.end)
    }

    fn covers(&self, caller: u32, va: u64, bytes: u64) -> bool {
        let Some(end) = va.checked_add(bytes) else { return false };
        let mut at = va;
        while at < end {
            let Some(m) = self
                .mappings
                .iter()
                .find(|m| m.caller == caller && m.start <= at && at < m.end)
            else {
                return false;
            };
            at = m.end;
        }
        true
    }

    fn free_for_frame(&self, va: u64, bytes: u64) -> Result<(), &'static str> {
        if !valid_va_range(va, bytes) || va < VA_USABLE_START || va + bytes > VA_USABLE_END {
            return Err("range");
        }
        let end = va + bytes;
        if self.mappings.iter().any(|m| m.start < end && va < m.end)
            || self.sparse.iter().any(|s| s.start < end && va < s.end)
        {
            return Err("address_in_use");
        }
        Ok(())
    }

    fn carve(&mut self, va: u64, end: u64, only_caller: Option<u32>) -> Result<(), ()> {
        let splits = self
            .mappings
            .iter()
            .filter(|m| !only_caller.is_some_and(|c| m.caller != c) && m.start < va && m.end > end)
            .count();
        if self.mappings.len() + splits > MAX_MAPPINGS {
            return Err(());
        }
        let mut next = Vec::with_capacity(self.mappings.len() + splits);
        let old = core::mem::take(&mut self.mappings);
        for m in old {
            if only_caller.is_some_and(|c| m.caller != c) || m.end <= va || m.start >= end {
                next.push(m);
                continue;
            }
            let ov_start = m.start.max(va);
            let ov_end = m.end.min(end);
            let ov_pages = (ov_end - ov_start) / PAGE;
            self.adjust_bound(m.object, -(ov_pages as i64));
            if m.start < va && m.end > end {
                next.push(RefMapping { caller: m.caller, start: m.start, end: va, object: m.object });
                next.push(RefMapping { caller: m.caller, start: end, end: m.end, object: m.object });
            } else if m.start < va {
                next.push(RefMapping { caller: m.caller, start: m.start, end: va, object: m.object });
            } else if m.end > end {
                next.push(RefMapping { caller: m.caller, start: end, end: m.end, object: m.object });
            }
        }
        self.mappings = next;
        Ok(())
    }

    fn record_bind(&mut self, va: u64, bytes: u64, object: u64) -> Result<(), ()> {
        let Some(pin) = self.get(object) else { return Err(()) };
        if !valid_va_range(va, bytes) {
            return Err(());
        }
        let end = va + bytes;
        // Compute post-merge candidate on a clone so capacity check matches post-merge ceiling.
        let mut cand = Vec::with_capacity(self.mappings.len() + 2);
        let mut start = va;
        let mut stop = end;
        for &m in &self.mappings {
            if m.end <= va || m.start >= end {
                cand.push(m);
            } else if m.start < va && m.end > end {
                cand.push(RefMapping { caller: m.caller, start: m.start, end: va, object: m.object });
                cand.push(RefMapping { caller: m.caller, start: end, end: m.end, object: m.object });
            } else if m.start < va {
                cand.push(RefMapping { caller: m.caller, start: m.start, end: va, object: m.object });
            } else if m.end > end {
                cand.push(RefMapping { caller: m.caller, start: end, end: m.end, object: m.object });
            }
        }
        let mut merged = Vec::with_capacity(cand.len() + 1);
        for m in cand {
            if m.caller == pin.caller && m.object == object && (m.end == start || m.start == stop) {
                start = start.min(m.start);
                stop = stop.max(m.end);
            } else {
                merged.push(m);
            }
        }
        merged.push(RefMapping { caller: pin.caller, start, end: stop, object });
        if merged.len() > MAX_MAPPINGS {
            return Err(());
        }
        // Apply refcount deltas from overlaps in original mappings.
        let overlaps: Vec<(u64, u64)> = self
            .mappings
            .iter()
            .filter(|m| m.end > va && m.start < end)
            .map(|m| (m.object, (m.end.min(end) - m.start.max(va)) / PAGE))
            .collect();
        for (obj, pages) in overlaps {
            self.adjust_bound(obj, -(pages as i64));
        }
        self.adjust_bound(object, (bytes / PAGE) as i64);
        self.mappings = merged;
        Ok(())
    }

    fn record_unbind(&mut self, va: u64, bytes: u64) -> Result<(), ()> {
        if !valid_va_range(va, bytes) {
            return Err(());
        }
        self.carve(va, va + bytes, None)
    }

    fn record_unbind_for(&mut self, caller: u32, va: u64, bytes: u64) -> Result<(), ()> {
        if !valid_va_range(va, bytes) {
            return Err(());
        }
        self.carve(va, va + bytes, Some(caller))
    }

    fn record_sparse_for(&mut self, caller: u32, va: u64, bytes: u64, on: bool) -> Result<(), ()> {
        if !valid_va_range(va, bytes) || va >= VA_OWN_START {
            return Err(());
        }
        let end = va + bytes;
        let free = MAX_SPARSE - self.sparse.len();
        let mut splits = 0usize;
        let mut exact_freed = 0usize;
        for s in &self.sparse {
            if s.caller != caller {
                continue;
            }
            if s.start < va && s.end > end {
                splits += 1;
            } else if s.start >= va && s.end <= end {
                exact_freed += 1;
            }
        }
        if splits + usize::from(on) > free + exact_freed {
            return Err(());
        }
        let mut next = Vec::with_capacity(self.sparse.len() + splits + usize::from(on));
        for s in self.sparse.drain(..) {
            if s.caller != caller || s.end <= va || s.start >= end {
                next.push(s);
            } else if s.start < va && s.end > end {
                next.push(RefSparse { caller, start: s.start, end: va });
                next.push(RefSparse { caller, start: end, end: s.end });
            } else if s.start < va {
                next.push(RefSparse { caller, start: s.start, end: va });
            } else if s.end > end {
                next.push(RefSparse { caller, start: end, end: s.end });
            }
        }
        if on {
            next.push(RefSparse { caller, start: va, end });
        }
        self.sparse = next;
        Ok(())
    }

    fn clear_all_mappings(&mut self) {
        self.mappings.clear();
        self.sparse.clear();
        for p in &mut self.pins {
            p.bound_pages = 0;
        }
    }
}

struct XorShift64(u64);
impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

#[test]
fn differential_oracle_5000_random_ops() {
    const CALLERS: [u32; 4] = [10, 20, 30, 40];
    const UNIVERSE_PAGES: u64 = 96;
    let base = VA_USABLE_START + 0x40_0000;

    let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);
    let mut fast = PinTable::boxed();
    let mut oracle = RefPinTable::new();
    let mut all_objs: Vec<u64> = Vec::new();

    // Seed initial pins for all callers.
    for &c in &CALLERS {
        for k in 0..4u64 {
            let vram = k % 2 == 0;
            let o1 = if vram {
                fast.insert_vram(c, 0x3000_0000 + k * 0x10_0000, 128)
            } else {
                fast.insert(c, VA_OWN_START + u64::from(c) * 0x100_0000 + k * 0x10_0000, 0x1_0000_0000 + k * 0x10_0000, 128)
            };
            let o2 = oracle.insert_with_kind(
                c,
                if vram { 0 } else { VA_OWN_START + u64::from(c) * 0x100_0000 + k * 0x10_0000 },
                if vram { 0x3000_0000 + k * 0x10_0000 } else { 0x1_0000_0000 + k * 0x10_0000 },
                128,
                vram,
            );
            assert_eq!(o1, o2);
            all_objs.push(o1.unwrap());
        }
    }

    for step in 0..5000usize {
        let op = rng.range(100);
        let caller = CALLERS[rng.range(CALLERS.len())];
        let p0 = rng.range(UNIVERSE_PAGES as usize) as u64;
        let len_p = (rng.range(16) + 1) as u64;
        let va = base + p0 * PAGE;
        let bytes = len_p * PAGE;

        if op < 30 {
            // record_bind
            let obj = if !all_objs.is_empty() && rng.range(10) < 9 {
                all_objs[rng.range(all_objs.len())]
            } else {
                999_999
            };
            assert_eq!(
                fast.record_bind(va, bytes, obj),
                oracle.record_bind(va, bytes, obj),
                "step {step} record_bind mismatch"
            );
        } else if op < 45 {
            // record_unbind
            assert_eq!(
                fast.record_unbind(va, bytes),
                oracle.record_unbind(va, bytes),
                "step {step} record_unbind mismatch"
            );
        } else if op < 58 {
            // record_unbind_for
            assert_eq!(
                fast.record_unbind_for(caller, va, bytes),
                oracle.record_unbind_for(caller, va, bytes),
                "step {step} record_unbind_for mismatch"
            );
        } else if op < 72 {
            // record_sparse_for
            let on = rng.range(2) == 1;
            assert_eq!(
                fast.record_sparse_for(caller, va, bytes, on),
                oracle.record_sparse_for(caller, va, bytes, on),
                "step {step} record_sparse_for mismatch"
            );
        } else if op < 82 {
            // covers (both aligned and unaligned sub-page queries!)
            let byte_off = rng.range(PAGE as usize) as u64;
            let byte_len = rng.range((12 * PAGE) as usize) as u64;
            let qva = va.wrapping_add(byte_off);
            assert_eq!(
                fast.covers(caller, qva, byte_len),
                oracle.covers(caller, qva, byte_len),
                "step {step} covers mismatch"
            );
        } else if op < 88 {
            // insert new pin
            let pages = (rng.range(64) + 1) as u64;
            let vram = rng.range(2) == 0;
            let r_fast = if vram {
                fast.insert_vram(caller, 0x4000_0000 + (step as u64) * PAGE, pages)
            } else {
                fast.insert(caller, 0, 0x2_0000_0000 + (step as u64) * PAGE, pages)
            };
            let r_oracle = oracle.insert_with_kind(
                caller,
                0,
                if vram { 0x4000_0000 } else { 0x2_0000_0000 } + (step as u64) * PAGE,
                pages,
                vram,
            );
            assert_eq!(r_fast, r_oracle, "step {step} insert mismatch");
            if let Some(id) = r_fast {
                all_objs.push(id);
            }
        } else if op < 93 {
            // remove_if_unbound
            if !all_objs.is_empty() {
                let obj = all_objs[rng.range(all_objs.len())];
                assert_eq!(
                    fast.remove_if_unbound(obj),
                    oracle.remove_if_unbound(obj),
                    "step {step} remove_if_unbound mismatch"
                );
            }
        } else if op < 96 {
            // free_for_frame
            assert_eq!(
                fast.free_for_frame(va, bytes),
                oracle.free_for_frame(va, bytes),
                "step {step} free_for_frame mismatch"
            );
        } else if op < 99 {
            // force_remove (only when unbound, mirroring teardown order)
            if !all_objs.is_empty() {
                let obj = all_objs[rng.range(all_objs.len())];
                if oracle.get(obj).is_some_and(|p| p.bound_pages == 0) {
                    assert_eq!(
                        fast.force_remove(obj),
                        oracle.force_remove(obj),
                        "step {step} force_remove mismatch"
                    );
                }
            }
        } else {
            // periodic clear_all_mappings
            fast.clear_all_mappings();
            oracle.clear_all_mappings();
        }

        // Verify structural invariants and oracle parity periodically (every 10 steps + last).
        if step % 10 == 0 || step == 4999 {
            assert_eq!(fast.pin_count(), oracle.pin_count(), "step {step} pin_count");
            assert_eq!(fast.mapping_count(), oracle.mappings.len(), "step {step} mapping_count");
            for &c in &CALLERS {
                assert_eq!(fast.caller_pin_count(c), oracle.caller_pin_count(c));
            }
            for &obj in &all_objs {
                assert_eq!(fast.get(obj), oracle.get(obj), "step {step} get({obj})");
            }
            // Check sorted + disjoint invariant on mapped_ranges.
            let mut prev_end = 0u64;
            for (s, e) in fast.mapped_ranges() {
                assert!(s < e, "step {step} empty mapping");
                assert!(s >= prev_end, "step {step} unsorted/overlapping mappings");
                prev_end = e;
            }
            // Check page-by-page is_mapped & is_sparse parity across entire universe.
            for p in 0..(UNIVERSE_PAGES + 16) {
                let page_va = base + p * PAGE;
                assert_eq!(
                    fast.is_mapped(page_va),
                    oracle.is_mapped(page_va),
                    "step {step} is_mapped mismatch at page {p}"
                );
                assert_eq!(
                    fast.is_sparse(page_va),
                    oracle.is_sparse(page_va),
                    "step {step} is_sparse mismatch at page {p}"
                );
            }
            // Verify next_mapped_or_gap partitions [base, end) identically to is_mapped.
            let span_end = base + (UNIVERSE_PAGES + 16) * PAGE;
            let mut cur = base;
            while let Some((s, e, mapped)) = fast.next_mapped_or_gap(cur, span_end) {
                assert_eq!(s, cur);
                assert!(s < e && e <= span_end);
                let mut p = s;
                while p < e {
                    assert_eq!(oracle.is_mapped(p), mapped, "step {step} next_mapped_or_gap");
                    p += PAGE;
                }
                cur = e;
            }
            assert_eq!(cur, span_end);

            // Verify next_sparse_or_gap partitions [base, end) identically to is_sparse.
            let mut cur = base;
            while let Some((s, e, sp)) = fast.next_sparse_or_gap(cur, span_end) {
                assert_eq!(s, cur);
                assert!(s < e && e <= span_end);
                let mut p = s;
                while p < e {
                    assert_eq!(oracle.is_sparse(p), sp, "step {step} next_sparse_or_gap");
                    p += PAGE;
                }
                cur = e;
            }
            assert_eq!(cur, span_end);
        }
    }

    // Drain via pop_caller_mapping / pop_caller_sparse / pop_any_extent and verify bound_pages -> 0.
    for &c in &CALLERS[..2] {
        while fast.pop_caller_sparse(c).is_some() {}
        while fast.pop_caller_mapping(c).is_some() {}
        for pin in fast.caller_pins(c) {
            assert_eq!(pin.bound_pages, 0, "caller {c} pin {} still bound after pop", pin.object);
        }
    }
    while fast.pop_any_extent().is_some() {}
    assert_eq!(fast.mapping_count(), 0);
    assert_eq!(fast.sparse_ranges().count(), 0);
    for &c in &CALLERS {
        for pin in fast.caller_pins(c) {
            assert_eq!(pin.bound_pages, 0);
        }
    }
}

#[test]
fn edge_cases_overflow_capacity_atomic_touching_and_pin_hash_churn() {
    // 1. PinTable::new vs boxed vs init_in_place equivalence.
    let a = PinTable::new();
    let b = PinTable::boxed();
    let mut uninit = core::mem::MaybeUninit::<PinTable>::uninit();
    unsafe { PinTable::init_in_place(uninit.as_mut_ptr()) };
    let c = unsafe { uninit.assume_init() };
    assert_eq!((a.pin_count(), a.mapping_count()), (0, 0));
    assert_eq!((b.pin_count(), b.mapping_count()), (0, 0));
    assert_eq!((c.pin_count(), c.mapping_count()), (0, 0));

    // 2. Overflow & zero-length checks.
    let mut t = PinTable::boxed();
    let o1 = t.insert(1, 0, 0x1000, 16).unwrap();
    let o2 = t.insert(1, 0, 0x20000, 16).unwrap();
    let o3 = t.insert(2, 0, 0x40000, 16).unwrap();
    assert!(t.covers(1, u64::MAX, 0));
    assert!(!t.covers(1, u64::MAX, 1));
    assert!(!t.covers(1, u64::MAX - 4, 8));
    assert!(t.record_bind(u64::MAX - PAGE + 1, PAGE, o1).is_err());
    assert!(t.record_unbind(u64::MAX - PAGE + 1, PAGE).is_err());
    assert!(t.next_mapped_or_gap(VA_USABLE_START, VA_USABLE_START).is_none());
    assert!(t.next_sparse_or_gap(VA_USABLE_START, VA_USABLE_START).is_none());

    // 3. Touching adjacent mappings with different objects and different callers.
    let base = VA_USABLE_START;
    t.record_bind(base, 4 * PAGE, o1).unwrap();
    t.record_bind(base + 4 * PAGE, 4 * PAGE, o2).unwrap();
    t.record_bind(base + 8 * PAGE, 4 * PAGE, o3).unwrap();
    assert_eq!(t.mapping_count(), 3);
    // Same caller crosses o1+o2 boundary, stops at caller 2's o3.
    assert!(t.covers(1, base, 8 * PAGE));
    assert!(!t.covers(1, base, 8 * PAGE + 1));
    assert!(t.covers(2, base + 8 * PAGE, 4 * PAGE));
    // next_mapped_or_gap coalesces all 3 contiguous mapped intervals regardless of caller/object.
    assert_eq!(
        t.next_mapped_or_gap(base, base + 16 * PAGE),
        Some((base, base + 12 * PAGE, true))
    );
    assert_eq!(
        t.next_mapped_or_gap(base + 12 * PAGE, base + 16 * PAGE),
        Some((base + 12 * PAGE, base + 16 * PAGE, false))
    );

    // 4. Atomic capacity failure when splitting at MAX_MAPPINGS and MAX_MAPPINGS - 1.
    let mut full = PinTable::boxed();
    let fa = full.insert(7, 0, 0x1000, 4096).unwrap();
    let fb = full.insert(7, 0, 0x200_0000, 4096).unwrap();
    // Fill MAX_MAPPINGS - 1 disjoint 3-page mappings (stride 4 pages).
    for i in 0..(MAX_MAPPINGS - 1) as u64 {
        let va = VA_USABLE_START + i * 4 * PAGE;
        full.record_bind(va, 3 * PAGE, fa).unwrap();
    }
    assert_eq!(full.mapping_count(), MAX_MAPPINGS - 1);
    let expected_fa = (MAX_MAPPINGS - 1) as u64 * 3;
    assert_eq!(full.get(fa).unwrap().bound_pages, expected_fa);
    assert_eq!(full.get(fb).unwrap().bound_pages, 0);

    // Re-binding the middle of mapping 0 with `fb` would split 1 -> 3 (net +2 > 1 free slot):
    // MUST fail atomically without modifying mappings or bound_pages!
    assert!(full.record_bind(VA_USABLE_START + PAGE, PAGE, fb).is_err());
    assert_eq!(full.mapping_count(), MAX_MAPPINGS - 1);
    assert_eq!(full.get(fa).unwrap().bound_pages, expected_fa);
    assert_eq!(full.get(fb).unwrap().bound_pages, 0);

    // Unbinding the middle of mapping 0 needs +1 slot (fits at exact MAX_MAPPINGS) -> succeeds!
    assert!(full.record_unbind(VA_USABLE_START + PAGE, PAGE).is_ok());
    assert_eq!(full.mapping_count(), MAX_MAPPINGS);
    assert_eq!(full.get(fa).unwrap().bound_pages, expected_fa - 1);

    // Now at exact MAX_MAPPINGS: unbinding middle of mapping 1 needs +1 slot -> MUST fail atomically!
    let va1 = VA_USABLE_START + 4 * PAGE;
    assert!(full.record_unbind(va1 + PAGE, PAGE).is_err());
    assert_eq!(full.mapping_count(), MAX_MAPPINGS);
    assert_eq!(full.get(fa).unwrap().bound_pages, expected_fa - 1);
    assert!(full.is_mapped(va1 + PAGE));

    // Re-binding middle of mapping 0 with `fa` merges left+mid+right back (-1 slot) -> succeeds even at MAX_MAPPINGS!
    assert!(full.record_bind(VA_USABLE_START + PAGE, PAGE, fa).is_ok());
    assert_eq!(full.mapping_count(), MAX_MAPPINGS - 1);
    assert_eq!(full.get(fa).unwrap().bound_pages, expected_fa);

    // 5. Pin hash backward-shift deletion stress: 10,000 insert/delete cycles at full load.
    let mut ht = PinTable::boxed();
    let mut live: Vec<(u64, u64)> = Vec::with_capacity(MAX_PINS);
    for i in 0..MAX_PINS as u64 {
        let addr = 0x1000 + i * PAGE;
        let id = ht.insert(1, 0, addr, 4).unwrap();
        live.push((id, addr));
    }
    assert_eq!(ht.pin_count(), MAX_PINS);
    assert!(ht.insert(1, 0, 0x9999_0000, 4).is_none());

    let mut rng = XorShift64(0xDEAD_BEEF_CAFE_BABE);
    for cycle in 0..10_000u64 {
        let victim = rng.range(live.len());
        let (old_id, old_addr) = live.swap_remove(victim);
        let removed = ht.remove_if_unbound(old_id).unwrap();
        assert_eq!(removed.device_address, old_addr);
        assert!(ht.get(old_id).is_none());
        let new_addr = 0x1_0000_0000 + cycle * PAGE;
        let new_id = ht.insert(1, 0, new_addr, 4).unwrap();
        live.push((new_id, new_addr));
        if cycle % 500 == 0 {
            for &(id, addr) in &live {
                assert_eq!(ht.get(id).unwrap().device_address, addr);
            }
        }
    }
    for &(id, addr) in &live {
        assert_eq!(ht.get(id).unwrap().device_address, addr);
    }
}

#[test]
fn dynamic_vas_pte_and_mmio_parity_apply_sparse_and_unmap_range() {
    let make_vas = || {
        let local = LOCAL_BASE..LOCAL_BASE + gr_vm::TABLE_PAGES as u64 * PAGE;
        let root = LOCAL_BASE + gr_vm::ROOT_INDEX as u64 * PAGE;
        let pool_vram = ProgramVram::new(POOL_BASE..POOL_BASE + POOL_BYTES).unwrap();
        let slot = ProgramSlot::new(1).unwrap();
        DynamicVas::new(local, root, Some(PageTablePool::new(pool_vram, slot)))
    };

    let mut vas_ref = make_vas();
    let mut vas_fast = make_vas();
    let mut mmio_ref = FlatMmio::new();
    let mut mmio_fast = FlatMmio::new();
    let mut clock_ref = FakeClock(0);
    let mut clock_fast = FakeClock(0);

    let mut pins = PinTable::boxed();
    let o_vram = pins.insert_vram(10, 0x3000_0000, 2048).unwrap();
    let o_host = pins.insert(20, 0, 0x1_0000_0000, 1024).unwrap();

    let vram = 0x3000_0000u64..0x3080_0000u64;
    let host = 0x1_0000_0000u64..0x1_0040_0000u64;

    // Seed mappings spanning 2 MiB huge page, 64 KiB big pages, 4 KiB fragments,
    // legacy window, and replay range across BOTH VAS instances identically.
    let base = VA_USABLE_START + 0x40_0000;
    let setups: &[(u64, u64, bool)] = &[
        (LEGACY_BIND_START + PAGE, 4, false),
        (base, 512, true),                // 2 MiB aligned huge page
        (base + 0x20_0000 + 3 * PAGE, 17, false), // fragmented host mapping
        (base + 0x20_0000 + 64 * PAGE, 32, true), // 64 KiB big pages
        (base + 0x40_0000 - 2 * PAGE, 5, false),  // crosses 2 MiB window boundary!
        (VA_REPLAY_START + 2 * PAGE, 3, false),
    ];
    for &(va, pages, is_vram) in setups {
        let obj = if is_vram { o_vram } else { o_host };
        pins.record_bind(va, pages * PAGE, obj).unwrap();
        for (vas, mmio, clock) in [
            (&mut vas_ref, &mut mmio_ref, &mut clock_ref),
            (&mut vas_fast, &mut mmio_fast, &mut clock_fast),
        ] {
            if is_vram {
                unsafe { vas.map_vram(mmio, clock, va, pages, vram.start, vram.clone(), 6) }.unwrap();
            } else {
                unsafe { vas.map_coherent(mmio, clock, va, pages, host.start, host.clone(), 0) }.unwrap();
            }
        }
    }
    assert!(mmio_ref == mmio_fast);

    // 1. apply_sparse on/off across multi-window, legacy, replay, all-mapped, and unmapped spans.
    let sparse_spans: &[(u64, u64, bool)] = &[
        (LEGACY_BIND_START, 16, true),
        (base, 512, true),                // 100% mapped window (0 writes, 0 TLB flushes)
        (base, 1600, true),               // spans 4 windows with mapped & unmapped runs
        (VA_REPLAY_START, 16, true),
        (base + 0x20_0000, 128, false),   // clear subset
        (LEGACY_BIND_START, 16, false),
        (base, 1600, false),
    ];
    for &(va, pages, on) in sparse_spans {
        unsafe {
            vas_ref.apply_sparse(&mut mmio_ref, &mut clock_ref, va, pages, on, |p| pins.is_mapped(p))
        }
        .unwrap();
        unsafe {
            vas_fast.apply_sparse_pinned(&mut mmio_fast, &mut clock_fast, va, pages, on, &pins)
        }
        .unwrap();
        assert!(
            mmio_ref == mmio_fast,
            "apply_sparse parity mismatch at va={va:#x} pages={pages} on={on}"
        );
    }

    // 2. Multi-caller overlapping sparse ranges + unmap_range vs unmap_range_pinned parity.
    pins.record_sparse_for(10, base + 0x20_0000, 128 * PAGE, true).unwrap();
    pins.record_sparse_for(20, base + 0x20_0000 + 32 * PAGE, 200 * PAGE, true).unwrap();
    pins.record_sparse_for(10, base + 0x20_0000 + 232 * PAGE, 64 * PAGE, true).unwrap();
    pins.record_sparse_for(20, base + 0x40_0000, 512 * PAGE, true).unwrap(); // full 2 MiB sparse window

    let unmap_spans: &[(u64, u64)] = &[
        (base, 512),                      // zero sparse overlap, tears down 2 MiB huge page
        (base + 0x20_0000, 512),          // mixed multi-caller overlapping sparse window
        (base + 0x40_0000, 512),          // full 2 MiB sparse window
        (base + 0x60_0000, 256),          // unallocated window with zero sparse (no-op)
        (LEGACY_BIND_START, 16),          // legacy window
    ];
    for &(va, pages) in unmap_spans {
        unsafe {
            vas_ref.unmap_range(&mut mmio_ref, &mut clock_ref, va, pages, |p| pins.is_sparse(p))
        }
        .unwrap();
        unsafe {
            vas_fast.unmap_range_pinned(&mut mmio_fast, &mut clock_fast, va, pages, &pins)
        }
        .unwrap();
        assert!(
            mmio_ref == mmio_fast,
            "unmap_range parity mismatch at va={va:#x} pages={pages}"
        );
    }

    // Reject unaligned & overflowing spans cleanly across all entry points.
    assert!(unsafe {
        vas_fast.apply_sparse(&mut mmio_fast, &mut clock_fast, base + 1, 4, true, |_| false)
    }
    .is_err());
    assert!(unsafe {
        vas_fast.apply_sparse(&mut mmio_fast, &mut clock_fast, u64::MAX - PAGE + 1, 2, true, |_| false)
    }
    .is_err());
    assert!(unsafe {
        vas_fast.unmap_range(&mut mmio_fast, &mut clock_fast, base + 1, 4, |_| false)
    }
    .is_err());
    assert!(unsafe {
        vas_fast.unmap_range(&mut mmio_fast, &mut clock_fast, u64::MAX - PAGE + 1, 2, |_| false)
    }
    .is_err());
    assert!(unsafe {
        vas_fast.apply_sparse_pinned(&mut mmio_fast, &mut clock_fast, base + 1, 4, true, &pins)
    }
    .is_err());
    assert!(unsafe {
        vas_fast.unmap_range_pinned(&mut mmio_fast, &mut clock_fast, base + 1, 4, &pins)
    }
    .is_err());
    assert!(unsafe {
        vas_fast.apply_sparse_pinned(&mut mmio_fast, &mut clock_fast, u64::MAX - PAGE + 1, 2, true, &pins)
    }
    .is_err());
    assert!(unsafe {
        vas_fast.unmap_range_pinned(&mut mmio_fast, &mut clock_fast, u64::MAX - PAGE + 1, 2, &pins)
    }
    .is_err());
    assert_eq!(
        unsafe {
            vas_fast.map_coherent(&mut mmio_fast, &mut clock_fast, base + 1, 1, host.start, host.clone(), 0)
        },
        Err("outside_range")
    );
    assert_eq!(
        unsafe {
            vas_fast.map_coherent(&mut mmio_fast, &mut clock_fast, base, 1, u64::MAX - PAGE + 1, host.clone(), 0)
        },
        Err("leaf")
    );
    assert_eq!(
        unsafe {
            vas_fast.map_coherent(&mut mmio_fast, &mut clock_fast, base, 0, host.start, host.clone(), 0)
        },
        Ok(())
    );
    assert_eq!(
        unsafe { vas_fast.unmap_range(&mut mmio_fast, &mut clock_fast, base + 1, 0, |_| false) },
        Ok(())
    );
    assert_eq!(
        unsafe { vas_fast.apply_sparse(&mut mmio_fast, &mut clock_fast, base + 1, 0, true, |_| false) },
        Ok(())
    );
}

#[test]
#[ignore]
fn bench_vas_map_micro() {
    eprintln!("SIZEOF PinTable = {} bytes", core::mem::size_of::<PinTable>());

    // -------------------------------------------------------------------------
    // Benchmark 1: PinTable with 2,000 fragmented non-overlapping mappings,
    // 1,000 mixed ops (400 covers defeating last_hit, 400 record_bind w/ carve+split
    // & merge, 200 record_unbind) per sample.
    // -------------------------------------------------------------------------
    {
        let mut t = PinTable::boxed();
        let mut objs = Vec::with_capacity(64);
        for i in 0..64u64 {
            let obj = t.insert(41, 0, 0x1_0000_0000 + i * 0x100_0000, 4096).unwrap();
            objs.push(obj);
        }
        let alt_obj = t.insert(41, 0, 0x2_0000_0000, 4096).unwrap();
        let n_maps = 2000usize;
        let stride = 8 * PAGE;
        for i in 0..n_maps {
            let va = VA_USABLE_START + (i as u64) * stride;
            t.record_bind(va, 3 * PAGE, objs[i % objs.len()]).unwrap();
        }
        assert_eq!(t.mapping_count(), n_maps);

        let run_1000_ops = |t: &mut PinTable, seed: usize| -> u64 {
            let mut acc = 0u64;
            for step in 0..200usize {
                let a = (seed.wrapping_add(step) * 397) % n_maps;
                let b = (a + 997) % n_maps;
                let va_a = VA_USABLE_START + (a as u64) * stride;
                let va_b = VA_USABLE_START + (b as u64) * stride;
                let orig = objs[a % objs.len()];
                acc += u64::from(t.covers(41, black_box(va_a), 3 * PAGE));
                t.record_bind(black_box(va_a + PAGE), PAGE, alt_obj).unwrap();
                t.record_unbind(black_box(va_a + PAGE), PAGE).unwrap();
                acc += u64::from(t.covers(41, black_box(va_b), 3 * PAGE));
                t.record_bind(black_box(va_a + PAGE), PAGE, orig).unwrap();
            }
            acc
        };

        for w in 0..5 {
            black_box(run_1000_ops(&mut t, w));
        }
        assert_eq!(t.mapping_count(), n_maps);

        let mut samples = Vec::with_capacity(50);
        for s in 0..50 {
            let start = Instant::now();
            let acc = run_1000_ops(&mut t, s + 100);
            let elapsed = start.elapsed().as_nanos();
            black_box(acc);
            samples.push(elapsed);
        }
        assert_eq!(t.mapping_count(), n_maps);
        summarize_us("pin_table_2000_maps_1000_mixed_ops", &mut samples);
    }

    // -------------------------------------------------------------------------
    // Benchmark 1b: Pin lookup storm (pin_table with 1,008 pins, 10,000 get ops)
    // -------------------------------------------------------------------------
    {
        let mut t = PinTable::boxed();
        let mut objs = Vec::with_capacity(MAX_PINS - 16);
        for i in 0..(MAX_PINS - 16) as u64 {
            objs.push(t.insert(41, 0, 0x1_0000_0000 + i * 0x10_0000, 16).unwrap());
        }
        let run_gets = |t: &PinTable| -> u64 {
            let mut sum = 0u64;
            for k in 0..10_000usize {
                let obj = objs[(k * 131) % objs.len()];
                if let Some(pin) = t.get(black_box(obj)) {
                    sum = sum.wrapping_add(pin.device_address);
                }
            }
            sum
        };
        for _ in 0..5 {
            black_box(run_gets(&t));
        }
        let mut samples = Vec::with_capacity(50);
        for _ in 0..50 {
            let start = Instant::now();
            let sum = run_gets(&t);
            let elapsed = start.elapsed().as_nanos();
            black_box(sum);
            samples.push(elapsed);
        }
        summarize_us("pin_table_1008_pins_10000_get_ops", &mut samples);
    }

    // -------------------------------------------------------------------------
    // Benchmark 2a: DynamicVas::apply_sparse & apply_sparse_pinned over 16 MiB
    // (4,096 pages) with 2,000 active mappings (64 inside target, 1,936 elsewhere).
    // -------------------------------------------------------------------------
    {
        let mut t = PinTable::boxed();
        let mut objs = Vec::with_capacity(64);
        for i in 0..64u64 {
            objs.push(t.insert(41, 0, 0x1_0000_0000 + i * 0x100_0000, 4096).unwrap());
        }
        let target_va = VA_USABLE_START + 0x1000_0000;
        let target_pages = 4096u64;
        for i in 0..64u64 {
            let va = target_va + i * 64 * PAGE;
            t.record_bind(va, 16 * PAGE, objs[i as usize % objs.len()]).unwrap();
        }
        for i in 0..1936u64 {
            let va = VA_USABLE_START + i * 8 * PAGE;
            t.record_bind(va, 4 * PAGE, objs[i as usize % objs.len()]).unwrap();
        }
        assert_eq!(t.mapping_count(), 2000);

        let local = LOCAL_BASE..LOCAL_BASE + gr_vm::TABLE_PAGES as u64 * PAGE;
        let root = LOCAL_BASE + gr_vm::ROOT_INDEX as u64 * PAGE;
        let pool_vram = ProgramVram::new(POOL_BASE..POOL_BASE + POOL_BYTES).unwrap();
        let slot = ProgramSlot::new(1).unwrap();
        let mut vas = DynamicVas::new(local, root, Some(PageTablePool::new(pool_vram, slot)));
        let mut mmio = FlatMmio::new();
        let mut clock = FakeClock(0);

        for i in 0..5 {
            let on = i % 2 == 0;
            unsafe {
                vas.apply_sparse(&mut mmio, &mut clock, black_box(target_va), target_pages, on, |p| {
                    t.is_mapped(p)
                })
            }
            .unwrap();
        }
        let mut samples = Vec::with_capacity(40);
        for i in 0..40 {
            let on = i % 2 == 0;
            let start = Instant::now();
            unsafe {
                vas.apply_sparse(&mut mmio, &mut clock, black_box(target_va), target_pages, on, |p| {
                    t.is_mapped(p)
                })
            }
            .unwrap();
            samples.push(start.elapsed().as_nanos());
        }
        summarize_us("apply_sparse_16mib_2000maps_realistic_closure", &mut samples);

        for i in 0..5 {
            let on = i % 2 == 0;
            unsafe {
                vas.apply_sparse_pinned(&mut mmio, &mut clock, black_box(target_va), target_pages, on, &t)
            }
            .unwrap();
        }
        let mut samples_pinned = Vec::with_capacity(40);
        for i in 0..40 {
            let on = i % 2 == 0;
            let start = Instant::now();
            unsafe {
                vas.apply_sparse_pinned(&mut mmio, &mut clock, black_box(target_va), target_pages, on, &t)
            }
            .unwrap();
            samples_pinned.push(start.elapsed().as_nanos());
        }
        black_box(mmio.tlb_flushes);
        summarize_us("apply_sparse_16mib_2000maps_realistic_pinned", &mut samples_pinned);
    }

    // -------------------------------------------------------------------------
    // Benchmark 2b: DynamicVas::apply_sparse & apply_sparse_pinned over 16 MiB
    // (4,096 pages) with 2,000 alternating 1-page mappings packed inside target.
    // -------------------------------------------------------------------------
    {
        let mut t = PinTable::boxed();
        let mut objs = Vec::with_capacity(64);
        for i in 0..64u64 {
            objs.push(t.insert(41, 0, 0x1_0000_0000 + i * 0x100_0000, 4096).unwrap());
        }
        let target_va = VA_USABLE_START + 0x2000_0000;
        let target_pages = 4096u64;
        for i in 0..2000u64 {
            let va = target_va + i * 2 * PAGE;
            t.record_bind(va, PAGE, objs[i as usize % objs.len()]).unwrap();
        }
        assert_eq!(t.mapping_count(), 2000);

        let local = LOCAL_BASE..LOCAL_BASE + gr_vm::TABLE_PAGES as u64 * PAGE;
        let root = LOCAL_BASE + gr_vm::ROOT_INDEX as u64 * PAGE;
        let pool_vram = ProgramVram::new(POOL_BASE..POOL_BASE + POOL_BYTES).unwrap();
        let slot = ProgramSlot::new(1).unwrap();
        let mut vas = DynamicVas::new(local, root, Some(PageTablePool::new(pool_vram, slot)));
        let mut mmio = FlatMmio::new();
        let mut clock = FakeClock(0);

        for i in 0..5 {
            let on = i % 2 == 0;
            unsafe {
                vas.apply_sparse(&mut mmio, &mut clock, black_box(target_va), target_pages, on, |p| {
                    t.is_mapped(p)
                })
            }
            .unwrap();
        }
        let mut samples = Vec::with_capacity(40);
        for i in 0..40 {
            let on = i % 2 == 0;
            let start = Instant::now();
            unsafe {
                vas.apply_sparse(&mut mmio, &mut clock, black_box(target_va), target_pages, on, |p| {
                    t.is_mapped(p)
                })
            }
            .unwrap();
            samples.push(start.elapsed().as_nanos());
        }
        summarize_us("apply_sparse_16mib_2000maps_dense_closure", &mut samples);

        for i in 0..5 {
            let on = i % 2 == 0;
            unsafe {
                vas.apply_sparse_pinned(&mut mmio, &mut clock, black_box(target_va), target_pages, on, &t)
            }
            .unwrap();
        }
        let mut samples_pinned = Vec::with_capacity(40);
        for i in 0..40 {
            let on = i % 2 == 0;
            let start = Instant::now();
            unsafe {
                vas.apply_sparse_pinned(&mut mmio, &mut clock, black_box(target_va), target_pages, on, &t)
            }
            .unwrap();
            samples_pinned.push(start.elapsed().as_nanos());
        }
        black_box(mmio.tlb_flushes);
        summarize_us("apply_sparse_16mib_2000maps_dense_pinned", &mut samples_pinned);
    }

    // -------------------------------------------------------------------------
    // Benchmark 2c: DynamicVas::unmap_range & unmap_range_pinned over 16 MiB
    // (4,096 pages) with 32 active sparse ranges in PinTable.
    // -------------------------------------------------------------------------
    {
        let mut t = PinTable::boxed();
        let target_va = VA_USABLE_START + 0x3000_0000;
        let target_pages = 4096u64;
        for i in 0..32u64 {
            t.record_sparse_for(41, VA_USABLE_START + i * 16 * PAGE, 8 * PAGE, true).unwrap();
        }

        let local = LOCAL_BASE..LOCAL_BASE + gr_vm::TABLE_PAGES as u64 * PAGE;
        let root = LOCAL_BASE + gr_vm::ROOT_INDEX as u64 * PAGE;
        let pool_vram = ProgramVram::new(POOL_BASE..POOL_BASE + POOL_BYTES).unwrap();
        let slot = ProgramSlot::new(1).unwrap();
        let mut vas = DynamicVas::new(local, root, Some(PageTablePool::new(pool_vram, slot)));
        let mut mmio = FlatMmio::new();
        let mut clock = FakeClock(0);
        unsafe {
            vas.apply_sparse(&mut mmio, &mut clock, target_va, target_pages, true, |_| false)
        }
        .unwrap();

        for _ in 0..5 {
            unsafe {
                vas.unmap_range(&mut mmio, &mut clock, black_box(target_va), target_pages, |p| {
                    t.is_sparse(p)
                })
            }
            .unwrap();
        }
        let mut samples = Vec::with_capacity(40);
        for _ in 0..40 {
            let start = Instant::now();
            unsafe {
                vas.unmap_range(&mut mmio, &mut clock, black_box(target_va), target_pages, |p| {
                    t.is_sparse(p)
                })
            }
            .unwrap();
            samples.push(start.elapsed().as_nanos());
        }
        summarize_us("unmap_range_16mib_32sparse_closure", &mut samples);

        for _ in 0..5 {
            unsafe {
                vas.unmap_range_pinned(&mut mmio, &mut clock, black_box(target_va), target_pages, &t)
            }
            .unwrap();
        }
        let mut samples_pinned = Vec::with_capacity(40);
        for _ in 0..40 {
            let start = Instant::now();
            unsafe {
                vas.unmap_range_pinned(&mut mmio, &mut clock, black_box(target_va), target_pages, &t)
            }
            .unwrap();
            samples_pinned.push(start.elapsed().as_nanos());
        }
        black_box(mmio.tlb_flushes);
        summarize_us("unmap_range_16mib_32sparse_pinned", &mut samples_pinned);
    }
}
