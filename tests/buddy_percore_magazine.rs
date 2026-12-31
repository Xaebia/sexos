// SPDX-License-Identifier: GPL-3.0-only
//! Standalone host verification for `kernel/src/memory/allocator.rs` per-core
//! order-0 frame magazines (`MAG_CAP = 32`, `MAG_BATCH = 16`, 64B-aligned).
//!
//! Compile & run (zero Cargo RAM):
//!   rustc --edition=2021 --test tests/buddy_percore_magazine.rs -o /tmp/buddy_percore_magazine
//!   /tmp/buddy_percore_magazine

use std::collections::HashSet;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize};
use std::sync::{Arc, Barrier, Mutex};

const MAX_ORDER: usize = 18;
const PAGE_SIZE: u64 = 4096;
const FREE: u8 = 1;
const MAG_CACHED: u8 = 3;
const NIL: u64 = 0;
const MAG_CORES: usize = 128;
const MAG_CAP: usize = 32;
const MAG_BATCH: usize = 16;

#[repr(C)]
struct PageMetadata {
    state: AtomicU8,
    order: AtomicU8,
    next: AtomicU64,
    prev: AtomicU64,
}

struct Lists {
    heads: [u64; MAX_ORDER + 1],
}

#[repr(C, align(64))]
struct CoreMag(AtomicUsize, Mutex<(usize, [u64; MAG_CAP])>);

struct BuddyModel {
    lists: Mutex<Lists>,
    mags: Box<[CoreMag]>,
    meta: Box<[PageMetadata]>,
    free_pages: AtomicU64,
    online: AtomicUsize,
    initialized: AtomicBool,
    global_locks: AtomicU64,
}

impl BuddyModel {
    fn new(total_pages: usize, online: usize, initialized: bool) -> Self {
        let mags: Vec<CoreMag> = (0..MAG_CORES)
            .map(|_| CoreMag(AtomicUsize::new(0), Mutex::new((0, [0u64; MAG_CAP]))))
            .collect();
        let meta: Vec<PageMetadata> = (0..total_pages)
            .map(|_| PageMetadata {
                state: AtomicU8::new(0),
                order: AtomicU8::new(0),
                next: AtomicU64::new(0),
                prev: AtomicU64::new(0),
            })
            .collect();
        Self {
            lists: Mutex::new(Lists {
                heads: [NIL; MAX_ORDER + 1],
            }),
            mags: mags.into_boxed_slice(),
            meta: meta.into_boxed_slice(),
            free_pages: AtomicU64::new(0),
            online: AtomicUsize::new(online),
            initialized: AtomicBool::new(initialized),
            global_locks: AtomicU64::new(0),
        }
    }

    fn meta_opt(&self, phys: u64) -> Option<&PageMetadata> {
        let idx = (phys / PAGE_SIZE) as usize;
        self.meta.get(idx)
    }

    fn page(&self, phys: u64) -> &PageMetadata {
        self.meta_opt(phys).expect("BUDDY_NO_META")
    }

    fn lock_lists(&self) -> std::sync::MutexGuard<'_, Lists> {
        self.global_locks.fetch_add(1, Relaxed);
        self.lists.lock().unwrap()
    }

    fn with<R>(&self, f: impl FnOnce(&mut Lists) -> R) -> R {
        f(&mut self.lock_lists())
    }

    fn push(&self, l: &mut Lists, order: usize, phys: u64) {
        let m = self.page(phys);
        let head = l.heads[order];
        m.state.store(FREE, Relaxed);
        m.order.store(order as u8, Relaxed);
        m.prev.store(NIL, Relaxed);
        m.next.store(head, Relaxed);
        if head != NIL {
            self.page(head).prev.store(phys, Relaxed);
        }
        l.heads[order] = phys;
        self.free_pages.store(self.free_pages.load(Relaxed) + (1 << order), Relaxed);
    }

    fn unlink(&self, l: &mut Lists, order: usize, phys: u64) {
        let m = self.page(phys);
        debug_assert!(m.state.load(Relaxed) == FREE && m.order.load(Relaxed) as usize == order);
        let (prev, next) = (m.prev.load(Relaxed), m.next.load(Relaxed));
        if prev == NIL {
            l.heads[order] = next;
        } else {
            self.page(prev).next.store(next, Relaxed);
        }
        if next != NIL {
            self.page(next).prev.store(prev, Relaxed);
        }
        m.state.store(0, Relaxed);
        self.free_pages.store(self.free_pages.load(Relaxed) - (1 << order), Relaxed);
    }

    fn free_head(&self, phys: u64, order: usize) -> bool {
        self.meta_opt(phys)
            .is_some_and(|m| m.state.load(Relaxed) == FREE && m.order.load(Relaxed) as usize == order)
    }

    fn add_memory_region(&self, start_phys: u64, size: u64) {
        let mut start = (start_phys + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        let end = (start_phys + size) & !(PAGE_SIZE - 1);
        if start == NIL {
            start = PAGE_SIZE;
        }
        self.with(|l| {
            while start < end {
                let mut order = MAX_ORDER;
                while order > 0
                    && (start % (PAGE_SIZE << order) != 0 || start + (PAGE_SIZE << order) > end)
                {
                    order -= 1;
                }
                if self.meta_opt(start).is_none() {
                    break;
                }
                self.push(l, order, start);
                start += PAGE_SIZE << order;
            }
        });
    }

    fn core_slot(&self, core_id: usize) -> &CoreMag {
        let c = if self.initialized.load(Acquire) {
            core_id
        } else {
            0
        };
        &self.mags[c % MAG_CORES]
    }

    fn active_mags(&self) -> &[CoreMag] {
        &self.mags[..self.online.load(Acquire).clamp(1, MAG_CORES)]
    }

    fn flip(&self, phys: u64, from: u8, to: u8) {
        let st = &self.page(phys).state;
        let ok = st.compare_exchange(from, to, AcqRel, Acquire).is_ok();
        assert!(ok, "BUDDY_DOUBLE_FREE");
    }

    fn pop_list(&self, l: &mut Lists, order: usize) -> Option<u64> {
        let mut o = (order..=MAX_ORDER).find(|&o| l.heads[o] != NIL)?;
        let phys = l.heads[o];
        self.unlink(l, o, phys);
        while o > order {
            o -= 1;
            self.push(l, o, phys + (PAGE_SIZE << o));
        }
        self.page(phys).order.store(order as u8, Relaxed);
        Some(phys)
    }

    fn push_merged(&self, l: &mut Lists, phys: u64, order: usize) {
        let st = self.page(phys).state.load(Relaxed);
        assert!(st == 0, "BUDDY_DOUBLE_FREE");
        let (mut block, mut o) = (phys, order);
        while o < MAX_ORDER {
            let buddy = block ^ (PAGE_SIZE << o);
            if !self.free_head(buddy, o) {
                break;
            }
            self.unlink(l, o, buddy);
            block = block.min(buddy);
            o += 1;
        }
        self.push(l, o, block);
    }

    fn flush_mag(&self, s: &CoreMag, m: &mut (usize, [u64; MAG_CAP]), n: usize) {
        let keep = m.0.saturating_sub(n);
        if keep < m.0 {
            let mut l = self.lock_lists();
            s.0.store(keep, Relaxed);
            m.1[keep..m.0].iter().for_each(|&f| self.flip(f, MAG_CACHED, 0));
            self.push_batch_list(&mut l, &m.1[keep..m.0]);
            m.0 = keep;
        }
    }

    fn drain_mags(&self) {
        for s in self.active_mags().iter().filter(|s| s.0.load(Acquire) != 0) {
            self.flush_mag(s, &mut s.1.lock().unwrap(), MAG_CAP);
        }
    }

    fn pop_batch_list(&self, l: &mut Lists, out: &mut [u64]) -> usize {
        let mut got = 0;
        while got < out.len() {
            let rem = out.len() - got;
            let want = ((usize::BITS - 1 - rem.leading_zeros()) as usize).min(MAX_ORDER);
            let Some(mut o) = (0..=want)
                .rev()
                .chain(want + 1..=MAX_ORDER)
                .find(|&o| l.heads[o] != NIL)
            else {
                break;
            };
            let phys = l.heads[o];
            self.unlink(l, o, phys);
            while (1usize << o) > rem {
                o -= 1;
                self.push(l, o, phys + (PAGE_SIZE << o));
            }
            for (i, dst) in out[got..got + (1 << o)].iter_mut().enumerate() {
                *dst = phys + i as u64 * PAGE_SIZE;
            }
            got += 1 << o;
        }
        got
    }

    fn push_batch_list(&self, l: &mut Lists, addrs: &[u64]) {
        let mut i = 0;
        while i < addrs.len() {
            let (base, mut o) = (addrs[i], 0);
            while o < MAX_ORDER
                && base & ((PAGE_SIZE << (o + 1)) - 1) == 0
                && i + (2 << o) <= addrs.len()
                && (1 << o..2 << o).all(|k| addrs[i + k] == base + k as u64 * PAGE_SIZE)
            {
                o += 1;
            }
            let n = 1 << o;
            assert!(
                addrs[i + 1..i + n]
                    .iter()
                    .all(|&p| self.page(p).state.load(Relaxed) == 0),
                "BUDDY_DOUBLE_FREE"
            );
            self.push_merged(l, base, o);
            i += n;
        }
    }

    fn alloc_batch(&self, core_id: usize, out: &mut [u64]) -> usize {
        if out.is_empty() {
            return 0;
        }
        let mut got = {
            let s = self.core_slot(core_id);
            let m = &mut *s.1.lock().unwrap();
            let mut got = out.len().min(m.0);
            m.0 -= got;
            out[..got].copy_from_slice(&m.1[m.0..m.0 + got]);
            out[..got].iter().for_each(|&f| self.flip(f, MAG_CACHED, 0));
            s.0.store(m.0, Release);
            if got < out.len() {
                let rem = out.len() - got;
                let mut l = self.lock_lists();
                got += self.pop_batch_list(&mut l, &mut out[got..]);
                if got == out.len() && rem < MAG_BATCH {
                    m.0 = self.pop_batch_list(&mut l, &mut m.1[..MAG_BATCH - rem]);
                    m.1[..m.0].iter().for_each(|&f| self.flip(f, 0, MAG_CACHED));
                    s.0.store(m.0, Release);
                }
            }
            got
        };
        if got < out.len() {
            self.drain_mags();
            got += self.with(|l| self.pop_batch_list(l, &mut out[got..]));
        }
        got
    }

    fn alloc(&self, core_id: usize, order: usize) -> Option<u64> {
        if order == 0 {
            let mut f = [0u64; 1];
            return (self.alloc_batch(core_id, &mut f) == 1).then_some(f[0]);
        }
        if order > MAX_ORDER {
            return None;
        }
        self.with(|l| self.pop_list(l, order)).or_else(|| {
            self.drain_mags();
            self.with(|l| self.pop_list(l, order))
        })
    }

    fn carve(&self, l: &mut Lists, phys: u64) {
        for order in 0..=MAX_ORDER {
            let head = phys & !((PAGE_SIZE << order) - 1);
            if !self.free_head(head, order) {
                continue;
            }
            self.unlink(l, order, head);
            let (mut block, mut o) = (head, order);
            while o > 0 {
                o -= 1;
                let upper = block + (PAGE_SIZE << o);
                let (keep, next) = if phys >= upper {
                    (block, upper)
                } else {
                    (upper, block)
                };
                self.push(l, o, keep);
                block = next;
            }
            return;
        }
    }

    fn reserve_frame(&self, phys: u64) {
        let phys = phys & !(PAGE_SIZE - 1);
        self.drain_mags();
        self.with(|l| self.carve(l, phys));
    }

    fn free_batch(&self, core_id: usize, addrs: &[u64]) {
        assert!(addrs.iter().all(|&p| p % PAGE_SIZE == 0 && p != NIL), "BUDDY_FREE_SHAPE");
        if addrs.is_empty() {
            return;
        }
        let (s, mut spill) = (self.core_slot(core_id), addrs);
        if addrs.len() < MAG_BATCH || s.0.load(Relaxed) < MAG_CAP {
            let m = &mut *s.1.lock().unwrap();
            let split = if addrs.len() < MAG_BATCH {
                0
            } else {
                addrs.len().saturating_sub(MAG_CAP - m.0)
            };
            let tail = &addrs[split..];
            tail.iter().for_each(|&p| self.flip(p, 0, MAG_CACHED));
            if m.0 + tail.len() > MAG_CAP {
                self.flush_mag(s, m, MAG_BATCH);
            }
            m.1[m.0..m.0 + tail.len()].copy_from_slice(tail);
            m.0 += tail.len();
            s.0.store(m.0, Release);
            spill = &addrs[..split];
        }
        if !spill.is_empty() {
            self.push_batch_list(&mut self.lock_lists(), spill);
        }
    }

    fn free(&self, core_id: usize, phys: u64, order: usize) {
        assert!(
            phys % (PAGE_SIZE << order) == 0 && phys != NIL && order <= MAX_ORDER,
            "BUDDY_FREE_SHAPE"
        );
        if order == 0 {
            self.free_batch(core_id, &[phys]);
        } else {
            self.with(|l| self.push_merged(l, phys, order));
        }
    }

    fn free_frames(&self) -> u64 {
        let mags: usize = self.active_mags().iter().map(|s| s.0.load(Relaxed)).sum();
        self.free_pages.load(Relaxed) + mags as u64
    }
}

#[test]
fn core_mag_is_64b_aligned() {
    assert_eq!(std::mem::align_of::<CoreMag>(), 64);
    assert_eq!(std::mem::size_of::<CoreMag>() % 64, 0);
}

#[test]
fn steady_state_order0_burst_bypasses_global_lock() {
    let b = BuddyModel::new(1024, 4, true);
    b.add_memory_region(PAGE_SIZE, 512 * PAGE_SIZE);

    // Warm 32 pages once (2 batch refills of 16 -> 2 global locks).
    let mut frames = Vec::with_capacity(32);
    let before_warm = b.global_locks.load(Relaxed);
    for _ in 0..32 {
        frames.push(b.alloc(0, 0).unwrap());
    }
    assert_eq!(b.global_locks.load(Relaxed) - before_warm, 2);

    // Steady-state 32-page free + 32-page alloc cycles hit magazine 100% (0 global locks!).
    let steady_start = b.global_locks.load(Relaxed);
    for _ in 0..20 {
        for f in frames.drain(..) {
            b.free(0, f, 0);
        }
        for _ in 0..32 {
            frames.push(b.alloc(0, 0).unwrap());
        }
    }
    assert_eq!(
        b.global_locks.load(Relaxed),
        steady_start,
        "32-page steady-state burst must take zero global buddy locks"
    );
    for f in frames {
        b.free(0, f, 0);
    }

    // Streaming burst of 320 allocs: at most 1 global lock per MAG_BATCH (16) -> 15/16 bypass!
    let stream_start = b.global_locks.load(Relaxed);
    let mut streamed = Vec::with_capacity(320);
    for _ in 0..320 {
        streamed.push(b.alloc(1, 0).unwrap());
    }
    let stream_locks = b.global_locks.load(Relaxed) - stream_start;
    assert_eq!(stream_locks, 320 / MAG_BATCH as u64);

    // Streaming free of 320 pages: at most 1 spill per MAG_BATCH after filling MAG_CAP.
    let free_start = b.global_locks.load(Relaxed);
    for f in streamed {
        b.free(1, f, 0);
    }
    let free_locks = b.global_locks.load(Relaxed) - free_start;
    assert!(free_locks <= 320 / MAG_BATCH as u64);
    assert_eq!(b.free_frames(), 512);
}

#[test]
fn high_order_oom_drains_magazines_and_coalesces() {
    // Aligned 64-page (order 6) region at 64 * PAGE_SIZE.
    let base = 64 * PAGE_SIZE;
    let b = BuddyModel::new(256, 4, true);
    b.add_memory_region(base, 64 * PAGE_SIZE);
    assert_eq!(b.free_frames(), 64);

    // Pull all 64 pages out as order-0 across cores 0 and 1, then free them back
    // into cores 0 and 1's magazines (32 pages in core 0's mag, 32 in core 1's mag).
    let mut c0 = Vec::new();
    let mut c1 = Vec::new();
    for _ in 0..32 {
        c0.push(b.alloc(0, 0).unwrap());
        c1.push(b.alloc(1, 0).unwrap());
    }
    assert_eq!(b.free_frames(), 0);
    assert!(b.alloc(2, 0).is_none());

    for f in c0 {
        b.free(0, f, 0);
    }
    for f in c1 {
        b.free(1, f, 0);
    }
    // All 64 pages now sit inside per-core magazines (global buddy lists are empty!).
    assert_eq!(b.free_pages.load(Relaxed), 0);
    assert_eq!(b.free_frames(), 64);

    // High-order allocation (order 6 = 64 contiguous pages) MUST drain magazines & coalesce!
    let big = b.alloc(2, 6).expect("order-6 alloc must coalesce drained magazines");
    assert_eq!(big, base);
    assert_eq!(b.free_frames(), 0);

    // Return order-6, test order-2 split across two cores' magazines.
    b.free(2, big, 6);
    assert_eq!(b.free_frames(), 64);
    let mut all = Vec::new();
    while let Some(f) = b.alloc(0, 0) {
        all.push(f);
    }
    assert_eq!(all.len(), 64);
    // Free 4 pages of one aligned order-2 block: 2 to core 0, 2 to core 1.
    let aligned4 = all
        .iter()
        .copied()
        .find(|&p| p % (4 * PAGE_SIZE) == 0)
        .unwrap();
    for i in 0..4u64 {
        let p = aligned4 + i * PAGE_SIZE;
        let core = (i % 2) as usize;
        b.free(core, p, 0);
    }
    assert_eq!(b.free_pages.load(Relaxed), 0);
    assert_eq!(b.free_frames(), 4);
    let got = b.alloc(3, 2).expect("order-2 must coalesce across cores 0 and 1");
    assert_eq!(got, aligned4);
    assert_eq!(b.free_frames(), 0);
}

#[test]
fn order0_oom_drains_remote_magazine() {
    let b = BuddyModel::new(64, 4, true);
    b.add_memory_region(PAGE_SIZE, 16 * PAGE_SIZE);

    // Core 0 takes 1 page -> refills 15 into core 0's magazine; global lists now empty.
    let first = b.alloc(0, 0).unwrap();
    assert_eq!(b.free_pages.load(Relaxed), 0);
    assert_eq!(b.free_frames(), 15);

    // Core 1 asks for 1 page -> must drain core 0's magazine instead of spuriously OOMing!
    let second = b.alloc(1, 0).expect("core 1 must reclaim from core 0 magazine");
    assert_ne!(first, second);
    assert_eq!(b.free_frames(), 14);
}

#[test]
fn reserve_frame_protects_page_cached_in_magazine() {
    let b = BuddyModel::new(128, 4, true);
    b.add_memory_region(PAGE_SIZE, 64 * PAGE_SIZE);
    assert_eq!(b.free_frames(), 64);

    // Allocate 20 pages on core 0 and 20 on core 1, then free them into their magazines.
    let p_core0: Vec<u64> = (0..20).map(|_| b.alloc(0, 0).unwrap()).collect();
    let p_core1: Vec<u64> = (0..20).map(|_| b.alloc(1, 0).unwrap()).collect();
    for &p in &p_core0 {
        b.free(0, p, 0);
    }
    for &p in &p_core1 {
        b.free(1, p, 0);
    }

    let target0 = p_core0[7];
    let target1 = p_core1[13];
    assert_eq!(b.page(target0).state.load(Acquire), MAG_CACHED);
    assert_eq!(b.page(target1).state.load(Acquire), MAG_CACHED);

    // Reserve both cached frames; reserve target0 twice to confirm idempotency.
    b.reserve_frame(target0);
    b.reserve_frame(target0);
    b.reserve_frame(target1);
    assert_eq!(b.free_frames(), 62);

    // Exhaust every remaining frame and ensure neither reserved page is ever handed out.
    let mut handed = HashSet::new();
    while let Some(f) = b.alloc(2, 0) {
        assert!(handed.insert(f), "duplicate frame {f:#x}");
    }
    assert_eq!(handed.len(), 62);
    assert!(!handed.contains(&target0), "reserved target0 was handed out!");
    assert!(!handed.contains(&target1), "reserved target1 was handed out!");
    assert_eq!(b.free_frames(), 0);
}

#[test]
fn free_frames_accounting_exact_across_all_paths() {
    let b = BuddyModel::new(256, 4, true);
    b.add_memory_region(PAGE_SIZE, 100 * PAGE_SIZE);
    let mut expected = 100u64;
    assert_eq!(b.free_frames(), expected);

    // Order-0 allocs (refill + fast-path).
    let mut held0 = Vec::new();
    for _ in 0..40 {
        held0.push(b.alloc(0, 0).unwrap());
        expected -= 1;
        assert_eq!(b.free_frames(), expected);
    }
    // Order-2 alloc.
    let blk2 = b.alloc(1, 2).unwrap();
    expected -= 4;
    assert_eq!(b.free_frames(), expected);

    // Reserve an allocated page (must be a no-op on free_frames).
    b.reserve_frame(held0[0]);
    assert_eq!(b.free_frames(), expected);

    // Free order-0s (fast-path + spill past MAG_CAP = 32).
    for f in held0.drain(..) {
        b.free(0, f, 0);
        expected += 1;
        assert_eq!(b.free_frames(), expected);
    }

    // Reserve a page sitting in magazine.
    b.reserve_frame(PAGE_SIZE * 5);
    expected -= 1;
    assert_eq!(b.free_frames(), expected);

    // Free order-2.
    b.free(1, blk2, 2);
    expected += 4;
    assert_eq!(b.free_frames(), expected);
    assert_eq!(expected, 99);
}

#[test]
#[should_panic(expected = "BUDDY_DOUBLE_FREE")]
fn double_free_into_magazine_panics() {
    let b = BuddyModel::new(64, 2, true);
    b.add_memory_region(PAGE_SIZE, 32 * PAGE_SIZE);
    let f = b.alloc(0, 0).unwrap();
    b.free(0, f, 0);
    b.free(0, f, 0);
}

#[test]
fn early_boot_uninitialized_core_local_safe() {
    // Before INITIALIZED=true, any core_id safely routes to slot 0 without touching CoreLocal.
    let b = BuddyModel::new(128, 1, false);
    b.add_memory_region(PAGE_SIZE, 64 * PAGE_SIZE);
    let f = b.alloc(99, 0).unwrap();
    b.free(99, f, 0);
    assert_eq!(b.free_frames(), 64);

    // Once SMP comes online, cores use independent magazines.
    b.online.store(8, Release);
    b.initialized.store(true, Release);
    let frames: Vec<u64> = (0..8).map(|c| b.alloc(c, 0).unwrap()).collect();
    let unique: HashSet<u64> = frames.iter().copied().collect();
    assert_eq!(unique.len(), 8);
    assert_eq!(b.free_frames(), 56);
}

#[test]
fn multithreaded_smp_zero_duplicates_and_exact_conservation() {
    const TOTAL: usize = 1024;
    const THREADS: usize = 8;
    let b = Arc::new(BuddyModel::new(TOTAL + 16, THREADS, true));
    b.add_memory_region(PAGE_SIZE, (TOTAL as u64) * PAGE_SIZE);
    let owners: Arc<Vec<AtomicU8>> = Arc::new((0..TOTAL + 16).map(|_| AtomicU8::new(0)).collect());
    let start = Arc::new(Barrier::new(THREADS));

    let mut handles = Vec::new();
    for core in 0..THREADS {
        let b = Arc::clone(&b);
        let owners = Arc::clone(&owners);
        let start = Arc::clone(&start);
        handles.push(std::thread::spawn(move || {
            start.wait();
            let mut local: Vec<(u64, usize)> = Vec::new();
            for step in 0..1200usize {
                let order = if step % 37 == 0 { 2 } else if step % 13 == 0 { 1 } else { 0 };
                if let Some(p) = b.alloc(core, order) {
                    let count = 1usize << order;
                    let base_idx = (p / PAGE_SIZE) as usize;
                    for off in 0..count {
                        assert_eq!(
                            owners[base_idx + off].swap(1, AcqRel),
                            0,
                            "DUPLICATE HANDOUT phys={:#x} order={order}",
                            p + (off as u64) * PAGE_SIZE
                        );
                    }
                    local.push((p, order));
                }
                if local.len() >= 24 || (step % 5 == 0 && !local.is_empty()) {
                    let (p, order) = local.swap_remove(step % local.len());
                    let count = 1usize << order;
                    let base_idx = (p / PAGE_SIZE) as usize;
                    for off in 0..count {
                        assert_eq!(owners[base_idx + off].swap(0, AcqRel), 1);
                    }
                    b.free(core, p, order);
                }
            }
            for (p, order) in local {
                let count = 1usize << order;
                let base_idx = (p / PAGE_SIZE) as usize;
                for off in 0..count {
                    assert_eq!(owners[base_idx + off].swap(0, AcqRel), 1);
                }
                b.free(core, p, order);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(b.free_frames(), TOTAL as u64);
    assert!(owners.iter().all(|o| o.load(Acquire) == 0));
    // Verify everything can coalesce back after draining.
    b.drain_mags();
    assert_eq!(b.free_pages.load(Acquire), TOTAL as u64);
    assert_eq!(b.free_frames(), TOTAL as u64);
}

#[test]
fn alloc_batch_and_free_batch_lock_reduction_and_coalescing() {
    let base = 4096 * PAGE_SIZE;
    let b = BuddyModel::new(8192 + 4096, 4, true);
    b.add_memory_region(base, 4096 * PAGE_SIZE);
    assert_eq!(b.free_frames(), 4096);

    for &n in &[256usize, 4096] {
        let mut buf = vec![0u64; n];
        let locks_before = b.global_locks.load(Relaxed);
        assert_eq!(b.alloc_batch(0, &mut buf), n);
        let alloc_locks = b.global_locks.load(Relaxed) - locks_before;
        assert_eq!(alloc_locks, 1, "alloc_batch({n}) must take 1 global lock");
        let unique: HashSet<u64> = buf.iter().copied().collect();
        assert_eq!(unique.len(), n);
        assert_eq!(b.free_frames(), (4096 - n) as u64);

        let free_before = b.global_locks.load(Relaxed);
        b.free_batch(0, &buf);
        let free_locks = b.global_locks.load(Relaxed) - free_before;
        assert_eq!(free_locks, 1, "free_batch({n}) must take 1 global lock");
        assert_eq!(b.free_frames(), 4096);
    }

    // All 4096 pages must coalesce back into one aligned order-12 block!
    let big = b.alloc(2, 12).expect("order-12 must coalesce after batch free");
    assert_eq!(big, base);
    assert_eq!(b.free_frames(), 0);
    b.free(2, big, 12);
    assert_eq!(b.free_frames(), 4096);
}

#[test]
fn alloc_batch_non_power_of_two_oom_remote_drain_and_rollback() {
    let b = BuddyModel::new(512, 4, true);
    b.add_memory_region(PAGE_SIZE, 200 * PAGE_SIZE);

    // Various non-power-of-two sizes + empty slice.
    let mut empty = [];
    assert_eq!(b.alloc_batch(0, &mut empty), 0);
    b.free_batch(0, &empty);
    for &sz in &[1usize, 3, 15, 16, 17, 31, 32, 33, 63, 64, 100, 199] {
        let mut out = vec![0u64; sz];
        assert_eq!(b.alloc_batch(0, &mut out), sz);
        assert_eq!(b.free_frames(), (200 - sz) as u64);
        assert_eq!(out.iter().copied().collect::<HashSet<_>>().len(), sz);
        b.free_batch(0, &out);
        assert_eq!(b.free_frames(), 200);
    }

    // Stash 32 frames on core 1 and 32 frames on core 2, drain rest on core 3.
    let mut c1 = vec![0u64; 32];
    let mut c2 = vec![0u64; 32];
    assert_eq!(b.alloc_batch(1, &mut c1), 32);
    assert_eq!(b.alloc_batch(2, &mut c2), 32);
    let mut c3 = vec![0u64; 136];
    assert_eq!(b.alloc_batch(3, &mut c3), 136);
    assert_eq!(b.free_frames(), 0);
    b.free_batch(1, &c1);
    b.free_batch(2, &c2);
    assert_eq!(b.free_pages.load(Relaxed), 0);
    assert_eq!(b.free_frames(), 64);

    // Core 0 asks for 80 frames: must reclaim all 64 from remote mags, return 64 (partial OOM).
    let mut req = vec![0u64; 80];
    let got = b.alloc_batch(0, &mut req);
    assert_eq!(got, 64);
    assert_eq!(b.free_frames(), 0);
    // Rollback all 64 + c3 -> exact conservation!
    b.free_batch(0, &req[..got]);
    b.free_batch(3, &c3);
    assert_eq!(b.free_frames(), 200);
}

#[test]
#[should_panic(expected = "BUDDY_DOUBLE_FREE")]
fn free_batch_small_double_free_at_capacity_boundary_panics() {
    let b = BuddyModel::new(128, 2, true);
    b.add_memory_region(PAGE_SIZE, 64 * PAGE_SIZE);
    let mut held = vec![0u64; MAG_CAP];
    assert_eq!(b.alloc_batch(0, &mut held), MAG_CAP);
    b.free_batch(0, &held);
    // Magazine is full (32). Double-freeing a frame in the upper half [16..32] MUST panic before flush!
    b.free_batch(0, &[held[MAG_CAP - 1]]);
}

#[test]
#[should_panic(expected = "BUDDY_DOUBLE_FREE")]
fn free_batch_large_coalesced_run_double_free_panics() {
    let b = BuddyModel::new(256, 2, true);
    b.add_memory_region(64 * PAGE_SIZE, 128 * PAGE_SIZE);
    let mut held = vec![0u64; 64];
    assert_eq!(b.alloc_batch(0, &mut held), 64);
    // Free page 1 individually so it sits MAG_CACHED while page 0 is still live.
    b.free(1, held[1], 0);
    // Batch-freeing the contiguous 64-page run MUST catch held[1] != 0!
    b.free_batch(0, &held);
}

#[test]
#[should_panic(expected = "BUDDY_FREE_SHAPE")]
fn free_batch_rejects_unaligned_or_zero() {
    let b = BuddyModel::new(64, 2, true);
    b.add_memory_region(PAGE_SIZE, 32 * PAGE_SIZE);
    let f = b.alloc(0, 0).unwrap();
    b.free_batch(0, &[f, f + 1]);
}

#[test]
fn multithreaded_smp_batch_alloc_free_zero_duplicates() {
    const TOTAL: usize = 2048;
    const THREADS: usize = 8;
    let b = Arc::new(BuddyModel::new(TOTAL + 64, THREADS, true));
    b.add_memory_region(64 * PAGE_SIZE, (TOTAL as u64) * PAGE_SIZE);
    let owners: Arc<Vec<AtomicU8>> = Arc::new((0..TOTAL + 64).map(|_| AtomicU8::new(0)).collect());
    let start = Arc::new(Barrier::new(THREADS));

    let mut handles = Vec::new();
    for core in 0..THREADS {
        let b = Arc::clone(&b);
        let owners = Arc::clone(&owners);
        let start = Arc::clone(&start);
        handles.push(std::thread::spawn(move || {
            start.wait();
            let mut batch = [0u64; 64];
            for step in 0..400usize {
                let want = ((step * 17 + core * 7) % 64) + 1;
                let got = b.alloc_batch(core, &mut batch[..want]);
                for &p in &batch[..got] {
                    let idx = (p / PAGE_SIZE) as usize;
                    assert_eq!(owners[idx].swap(1, AcqRel), 0, "DUPLICATE BATCH phys={p:#x}");
                }
                for &p in &batch[..got] {
                    let idx = (p / PAGE_SIZE) as usize;
                    assert_eq!(owners[idx].swap(0, AcqRel), 1);
                }
                b.free_batch(core, &batch[..got]);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(b.free_frames(), TOTAL as u64);
    assert!(owners.iter().all(|o| o.load(Acquire) == 0));
    b.drain_mags();
    assert_eq!(b.free_pages.load(Acquire), TOTAL as u64);
}

#[test]
fn source_contract_matches_allocator_rs() {
    let path = option_env!("CARGO_MANIFEST_DIR")
        .map(|d| format!("{d}/../kernel/src/memory/allocator.rs"))
        .unwrap_or_else(|| "kernel/src/memory/allocator.rs".to_string());
    let src = std::fs::read_to_string(&path)
        .or_else(|_| std::fs::read_to_string("kernel/src/memory/allocator.rs"))
        .expect("read kernel/src/memory/allocator.rs");

    assert!(src.contains("#[repr(C, align(64))]"));
    assert!(src.contains("align_of::<CoreMag>() == 64"));
    assert!(src.contains("const MAG_CAP: usize = 32;"));
    assert!(src.contains("const MAG_BATCH: usize = 16;"));
    assert!(src.contains("const MAG_CACHED: u8 = 3;"));
    assert!(src.contains("without_interrupts as no_irq"));
    assert!(src.contains("INITIALIZED.load(Acquire)"));
    assert!(src.contains("self.drain_mags();"));
    assert!(src.contains("self.active_mags()"));
    assert!(src.contains("pub fn alloc_batch(&self, out: &mut [u64]) -> usize"));
    assert!(src.contains("pub fn free_batch(&self, addrs: &[u64])"));
    assert!(src.contains("fn pop_batch_list("));
    assert!(src.contains("fn push_batch_list("));
}
