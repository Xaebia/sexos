// SPDX-License-Identifier: GPL-3.0-only
//! Host tests for `kernel/src/service_memory.rs` + `smp::tlb_spin_lock`:
//! - `tlb_spin_lock` pumps `tlb::service()` while contended (kills AB-BA TLB shootdown deadlock)
//! - CAS single-winner prevents double-free across 2 racing threads (plus failing non-CAS mutant)
//! - `app_resources::lent()` blocks freeing lent/unconfirmed frames in `hole`, `hole_range`, and `empty`
//! - `DRAINING` sentinel blocks concurrent refill during `lent()` check AND during `flush_pages()`
//! - `hole_range(512)` fires 8 chunked (64-page / 1 KiB stack) `flush_pages` outside `ARENAS` (never 512 IPIs)
//! - Multi-chunk 2048-page `hole_range` and `empty()` do ZERO heap allocations and strictly order every `give(frame)` after its chunk's `flush_pages`
//! - Out-of-arena, cross-PD, misaligned, zero-length, and arithmetic-overflow ranges are rejected
#![allow(dead_code)]
extern crate alloc;
extern crate self as spin;
extern crate self as x86_64;
extern crate self as sex_pdx;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Once};

struct CountingAlloc;
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) { System.dealloc(ptr, layout) }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        System.realloc(ptr, layout, new_size)
    }
}
#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

thread_local! {
    static ARENAS_HELD: Cell<bool> = const { Cell::new(false) };
}
static TLB_SERVICE_PUMPS: AtomicUsize = AtomicUsize::new(0);
static FLUSH_CALLS: AtomicUsize = AtomicUsize::new(0);
static FLUSH_IPIS: AtomicUsize = AtomicUsize::new(0);
static FLUSH_LAST_COUNT: AtomicUsize = AtomicUsize::new(0);
static FLUSH_LAST_VAS: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
static FLUSH_EPOCH: AtomicUsize = AtomicUsize::new(0);

pub struct Mutex<T> {
    inner: std::sync::Mutex<T>,
    track_arenas: bool,
}
pub struct MutexGuard<'a, T> {
    _guard: std::sync::MutexGuard<'a, T>,
    track_arenas: bool,
}
impl<T> core::ops::Deref for MutexGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T { &self._guard }
}
impl<T> core::ops::DerefMut for MutexGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T { &mut self._guard }
}
impl<T> Drop for MutexGuard<'_, T> {
    fn drop(&mut self) {
        if self.track_arenas { ARENAS_HELD.with(|h| h.set(false)); }
    }
}
impl<T> Mutex<T> {
    pub const fn new(v: T) -> Self {
        // Track lock residency for any `spin::Mutex` created by `service_memory` (`ARENAS`).
        Self { inner: std::sync::Mutex::new(v), track_arenas: true }
    }
    pub const fn untracked(v: T) -> Self {
        Self { inner: std::sync::Mutex::new(v), track_arenas: false }
    }
    pub fn lock(&self) -> MutexGuard<'_, T> {
        let g = self.inner.lock().unwrap();
        if self.track_arenas { ARENAS_HELD.with(|h| h.set(true)); }
        MutexGuard { _guard: g, track_arenas: self.track_arenas }
    }
    pub fn try_lock(&self) -> Option<MutexGuard<'_, T>> {
        let g = self.inner.try_lock().ok()?;
        if self.track_arenas { ARENAS_HELD.with(|h| h.set(true)); }
        Some(MutexGuard { _guard: g, track_arenas: self.track_arenas })
    }
}

#[derive(Clone, Copy)]
pub struct VirtAddr(u64);
impl VirtAddr { pub fn new(v: u64) -> Self { Self(v) } }
pub mod instructions {
    pub mod tlb { pub fn flush(_va: crate::VirtAddr) {} }
}

#[macro_export]
macro_rules! serial_println {
    ($($arg:tt)*) => {{ let _ = format_args!($($arg)*); }};
}

#[path = "../crates/sex-pdx/src/program_memory.rs"]
pub mod program_memory;
pub fn sys_yield() {}

mod app_resource_state {
    pub const PHYSICAL_MASK: u64 = 0x000F_FFFF_FFFF_F000;
}

mod ipc {
    pub struct Pd { pub pku_key: u8 }
    pub struct Registry;
    pub static DOMAIN_REGISTRY: Registry = Registry;
    static PDS: [Pd; 64] = [const { Pd { pku_key: 5 } }; 64];
    impl Registry {
        pub fn get(&self, id: u32) -> Option<&'static Pd> { PDS.get(id as usize) }
    }
}

mod smp {
    /// Same pattern as production `kernel/src/smp.rs::tlb_spin_lock`.
    pub(crate) fn tlb_spin_lock<T>(m: &'static crate::Mutex<T>) -> crate::MutexGuard<'static, T> {
        loop {
            if let Some(guard) = m.try_lock() { return guard; }
            tlb::service();
            core::hint::spin_loop();
        }
    }
    pub mod tlb {
        use core::sync::atomic::Ordering;
        use std::sync::Mutex;
        pub const BATCH: usize = 8;
        pub static FLUSH_HOOK: Mutex<Option<Box<dyn FnMut() + Send>>> = Mutex::new(None);
        pub fn service() { crate::TLB_SERVICE_PUMPS.fetch_add(1, Ordering::Relaxed); }
        pub fn flush_pages(count: usize, pages: impl Iterator<Item = u64>) {
            // Invariant: NEVER hold ARENAS lock while issuing a TLB shootdown!
            assert!(!crate::ARENAS_HELD.with(|h| h.get()), "FLUSH_WHILE_ARENAS_HELD");
            // Take hook out while invoking so concurrent threads never block on FLUSH_HOOK.
            let hook = FLUSH_HOOK.lock().unwrap().take();
            if let Some(mut f) = hook { f(); }
            crate::FLUSH_CALLS.fetch_add(1, Ordering::SeqCst);
            crate::FLUSH_LAST_COUNT.store(count, Ordering::SeqCst);
            let mut vas = crate::FLUSH_LAST_VAS.lock().unwrap();
            vas.clear();
            if count > BATCH {
                // Production `smp::tlb::flush_pages` collapses > BATCH into 1 EVERYTHING IPI.
                crate::FLUSH_IPIS.fetch_add(1, Ordering::SeqCst);
            } else {
                for va in pages {
                    vas.push(va);
                    crate::FLUSH_IPIS.fetch_add(1, Ordering::SeqCst);
                }
            }
            crate::FLUSH_EPOCH.fetch_add(1, Ordering::SeqCst);
        }
    }
}

mod app_resources {
    use std::collections::BTreeSet;
    use std::sync::Mutex;
    pub static LENT_SET: Mutex<BTreeSet<(u32, u64)>> = Mutex::new(BTreeSet::new());
    pub static BUSY_SET: Mutex<BTreeSet<(u32, u64)>> = Mutex::new(BTreeSet::new());
    pub static LENT_HOOK: Mutex<Option<Box<dyn FnMut(u32, u64) -> Option<bool> + Send>>> = Mutex::new(None);
    pub fn lent(pd: u32, frame: u64) -> Option<bool> {
        // Invariant: NEVER hold ARENAS lock while taking APPS lock inside `lent()`!
        assert!(!crate::ARENAS_HELD.with(|h| h.get()), "LENT_WHILE_ARENAS_HELD");
        let hook = LENT_HOOK.lock().unwrap().take();
        if let Some(mut hook) = hook {
            let res = hook(pd, frame);
            let mut slot = LENT_HOOK.lock().unwrap();
            if slot.is_none() { *slot = Some(hook); }
            return res;
        }
        if BUSY_SET.lock().unwrap().contains(&(pd, frame)) { return None; }
        Some(LENT_SET.lock().unwrap().contains(&(pd, frame)))
    }
}

mod program_frames {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;
    static NEXT_FRAME: AtomicU64 = AtomicU64::new(0x1000_0000);
    pub static LIVE_FRAMES: Mutex<BTreeMap<u64, usize>> = Mutex::new(BTreeMap::new());
    pub static FREED_LOG: Mutex<Vec<(u64, usize)>> = Mutex::new(Vec::new());
    pub static DOUBLE_FREES: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    pub fn take() -> Option<u64> {
        let f = NEXT_FRAME.fetch_add(4096, Ordering::Relaxed);
        let prev = LIVE_FRAMES.lock().unwrap().insert(f, 1);
        assert!(prev.is_none());
        Some(f)
    }
    pub fn give(frame: u64) {
        let epoch = crate::FLUSH_EPOCH.load(Ordering::SeqCst);
        FREED_LOG.lock().unwrap().push((frame, epoch));
        let mut live = LIVE_FRAMES.lock().unwrap();
        match live.remove(&frame) {
            Some(1) => {}
            _ => DOUBLE_FREES.lock().unwrap().push(frame),
        }
    }
    pub fn available() -> u64 { 65536 }
}

mod boot_memory {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;
    static NEXT_BASE: AtomicU64 = AtomicU64::new(0x4000_0000);
    static LEAVES: Mutex<BTreeMap<u64, usize>> = Mutex::new(BTreeMap::new());
    pub fn reserve_arena(_pkey: u8) -> (u64, usize) {
        let pages = 2048usize;
        let base = NEXT_BASE.fetch_add(0x0100_0000, Ordering::Relaxed);
        let slab: &'static [AtomicU64] = Box::leak(
            (0..pages).map(|_| AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice(),
        );
        let mut map = LEAVES.lock().unwrap();
        for (i, slot) in slab.iter().enumerate() {
            map.insert(base + i as u64 * 4096, slot as *const AtomicU64 as usize);
        }
        (base, pages)
    }
    pub fn existing_leaf_address(va: u64) -> Option<u64> {
        LEAVES.lock().unwrap().get(&va).map(|&p| p as u64)
    }
    pub fn arena_leaf(va: u64, _pkey: u8) -> Option<u64> { existing_leaf_address(va) }
}

#[path = "../kernel/src/service_memory.rs"]
mod service_memory;

static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
static INIT: Once = Once::new();
static FILES_BASE: AtomicU64 = AtomicU64::new(0);
static DENIM_BASE: AtomicU64 = AtomicU64::new(0);

fn init_arenas() -> (u64, u64) {
    INIT.call_once(|| {
        service_memory::reserve(11); // FILES_PD
        service_memory::reserve(51); // DENIM_PD
        FILES_BASE.store(service_memory::grow(11, 0).unwrap()[1], Ordering::Release);
        DENIM_BASE.store(service_memory::grow(51, 0).unwrap()[1], Ordering::Release);
    });
    (FILES_BASE.load(Ordering::Acquire), DENIM_BASE.load(Ordering::Acquire))
}

fn ensure_grown(pd: u32, want_total: u64) -> u64 {
    let cur = service_memory::grow(pd, 0).unwrap();
    let (base, mut grown) = (cur[1], cur[2]);
    while grown < want_total {
        let step = (want_total - grown).min(program_memory::MAX_PAGES_PER_CALL);
        let r = service_memory::grow(pd, step).unwrap();
        assert_eq!(r[0], program_memory::OK);
        grown = r[2];
    }
    base
}

fn reset_counters() {
    FLUSH_CALLS.store(0, Ordering::SeqCst);
    FLUSH_IPIS.store(0, Ordering::SeqCst);
    FLUSH_LAST_COUNT.store(0, Ordering::SeqCst);
    FLUSH_LAST_VAS.lock().unwrap().clear();
    *smp::tlb::FLUSH_HOOK.lock().unwrap() = None;
    *app_resources::LENT_HOOK.lock().unwrap() = None;
    program_frames::FREED_LOG.lock().unwrap().clear();
    program_frames::DOUBLE_FREES.lock().unwrap().clear();
    app_resources::LENT_SET.lock().unwrap().clear();
    app_resources::BUSY_SET.lock().unwrap().clear();
}

#[test]
fn tlb_spin_lock_pumps_service_while_contended() {
    static LOCK: Mutex<u64> = Mutex::untracked(0);
    let pumps_before = TLB_SERVICE_PUMPS.load(Ordering::Relaxed);
    let ready = Arc::new(Barrier::new(2));
    let r2 = Arc::clone(&ready);
    let h = std::thread::spawn(move || {
        let mut g = smp::tlb_spin_lock(&LOCK);
        r2.wait();
        while TLB_SERVICE_PUMPS.load(Ordering::Relaxed) == pumps_before {
            std::thread::yield_now();
        }
        *g += 1;
    });
    ready.wait();
    let g = smp::tlb_spin_lock(&LOCK);
    assert_eq!(*g, 1);
    drop(g);
    h.join().unwrap();
    assert!(TLB_SERVICE_PUMPS.load(Ordering::Relaxed) > pumps_before, "tlb::service must be pumped");
}

#[test]
fn cas_single_winner_prevents_double_free_across_two_threads() {
    let _serial = TEST_LOCK.lock().unwrap();
    let (base, _) = init_arenas();
    ensure_grown(11, 256);
    assert_eq!(service_memory::hole_range(11, base, 256, true), program_memory::OK);
    reset_counters();

    // 1. Two threads race on 64 individual `hole(11, va, false)` calls.
    for i in 0..64u64 {
        let va = base + i * 4096;
        let expected_frame = service_memory::frame(11, va).unwrap();
        let present_before = service_memory::present(11);
        let barrier = Arc::new(Barrier::new(2));
        let b1 = Arc::clone(&barrier);
        let t1 = std::thread::spawn(move || { b1.wait(); service_memory::hole(11, va, false) });
        barrier.wait();
        let r2 = service_memory::hole(11, va, false);
        let r1 = t1.join().unwrap();
        let mut results = [r1, r2];
        results.sort();
        assert_eq!(results, [program_memory::OK, program_memory::DENIED], "exactly one CAS winner");
        assert_eq!(service_memory::present(11), present_before - 1);
        assert!(service_memory::frame(11, va).is_none());
        let frees: Vec<_> = program_frames::FREED_LOG.lock().unwrap().iter().filter(|&&(f, _)| f == expected_frame).copied().collect();
        assert_eq!(frees.len(), 1, "frame {expected_frame:#x} freed {} times", frees.len());
    }
    assert!(program_frames::DOUBLE_FREES.lock().unwrap().is_empty());

    // 2. Two threads race on a 128-page `hole_range(11, base+64*4096, 128, false)`.
    reset_counters();
    let range_va = base + 64 * 4096;
    let range_frames: BTreeSet<u64> = (0..128).map(|i| service_memory::frame(11, range_va + i * 4096).unwrap()).collect();
    assert_eq!(range_frames.len(), 128);
    let barrier = Arc::new(Barrier::new(2));
    let b1 = Arc::clone(&barrier);
    let t1 = std::thread::spawn(move || { b1.wait(); service_memory::hole_range(11, range_va, 128, false) });
    barrier.wait();
    let r2 = service_memory::hole_range(11, range_va, 128, false);
    let r1 = t1.join().unwrap();
    assert_eq!((r1, r2), (program_memory::OK, program_memory::OK));
    assert!(program_frames::DOUBLE_FREES.lock().unwrap().is_empty(), "zero double-frees across racing range drain");
    let freed: Vec<u64> = program_frames::FREED_LOG.lock().unwrap().iter().map(|&(f, _)| f).collect();
    assert_eq!(freed.len(), 128);
    assert_eq!(freed.into_iter().collect::<BTreeSet<_>>(), range_frames);

    // 3. Two threads race on single-page refill `hole(11, va, true)`: one wins, zero frame leaks.
    for i in 0..32u64 {
        let va = base + i * 4096;
        let present_before = service_memory::present(11);
        let live_before = program_frames::LIVE_FRAMES.lock().unwrap().len();
        let barrier = Arc::new(Barrier::new(2));
        let b1 = Arc::clone(&barrier);
        let t1 = std::thread::spawn(move || { b1.wait(); service_memory::hole(11, va, true) });
        barrier.wait();
        let r2 = service_memory::hole(11, va, true);
        let r1 = t1.join().unwrap();
        let mut results = [r1, r2];
        results.sort();
        assert_eq!(results, [program_memory::OK, program_memory::DENIED]);
        assert_eq!(service_memory::present(11), present_before + 1);
        assert_eq!(
            program_frames::LIVE_FRAMES.lock().unwrap().len(),
            live_before + 1,
            "losing refill must never leak a frame"
        );
        assert!(program_frames::DOUBLE_FREES.lock().unwrap().is_empty());
    }
}

#[test]
fn lent_blocks_freeing_in_hole_hole_range_and_empty() {
    let _serial = TEST_LOCK.lock().unwrap();
    let (_, denim_base) = init_arenas();
    ensure_grown(51, 32);
    assert_eq!(service_memory::hole_range(51, denim_base, 32, true), program_memory::OK);
    reset_counters();

    let va_lent = denim_base + 3 * 4096;
    let va_busy = denim_base + 7 * 4096;
    let frame_lent = service_memory::frame(51, va_lent).unwrap();
    let frame_busy = service_memory::frame(51, va_busy).unwrap();
    app_resources::LENT_SET.lock().unwrap().insert((51, frame_lent));
    app_resources::BUSY_SET.lock().unwrap().insert((51, frame_busy));

    // Single-page `hole` refuses both lent (`Some(true)`) and busy (`None`), leaves leaf intact, frees nothing.
    assert_eq!(service_memory::hole(51, va_lent, false), program_memory::DENIED);
    assert_eq!(service_memory::hole(51, va_busy, false), program_memory::DENIED);
    assert_eq!(service_memory::frame(51, va_lent), Some(frame_lent));
    assert_eq!(service_memory::frame(51, va_busy), Some(frame_busy));
    assert_eq!(FLUSH_CALLS.load(Ordering::SeqCst), 0);
    assert!(program_frames::FREED_LOG.lock().unwrap().is_empty());

    // `hole_range(16)` frees the 14 non-lent pages in 1 flush, keeps the 2 lent/busy pages intact, returns DENIED.
    assert_eq!(service_memory::hole_range(51, denim_base, 16, false), program_memory::DENIED);
    assert_eq!(FLUSH_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(FLUSH_IPIS.load(Ordering::SeqCst), 1, "14 > BATCH(8) collapses to 1 EVERYTHING IPI");
    assert_eq!(service_memory::frame(51, va_lent), Some(frame_lent));
    assert_eq!(service_memory::frame(51, va_busy), Some(frame_busy));
    assert_eq!(program_frames::FREED_LOG.lock().unwrap().len(), 14);
    assert!(program_frames::FREED_LOG.lock().unwrap().iter().all(|&(f, _)| f != frame_lent && f != frame_busy));

    // `empty(51)` frees the remaining 16 non-lent pages, refuses the 2 lent/busy pages, leaves `present == 2`.
    reset_counters();
    app_resources::LENT_SET.lock().unwrap().insert((51, frame_lent));
    app_resources::BUSY_SET.lock().unwrap().insert((51, frame_busy));
    let freed = service_memory::empty(51);
    assert_eq!(freed, 16);
    assert_eq!(FLUSH_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(FLUSH_IPIS.load(Ordering::SeqCst), 1);
    assert_eq!(service_memory::present(51), 2);
    assert_eq!(service_memory::frame(51, va_lent), Some(frame_lent));
    assert_eq!(service_memory::frame(51, va_busy), Some(frame_busy));

    // Once unlent, `empty(51)` reclaims the final 2 pages.
    reset_counters();
    let freed_final = service_memory::empty(51);
    assert_eq!(freed_final, 2);
    assert_eq!(service_memory::present(51), 0);
    assert!(program_frames::DOUBLE_FREES.lock().unwrap().is_empty());
}

#[test]
fn lent_concurrent_refill_race_blocked_by_draining_sentinel() {
    // Barrier inside post-CAS `app_resources::lent()` while thread 2 attempts `hole(pd, va_lent, true)`:
    // `DRAINING` (non-present, non-zero) MUST block thread 2 so `f_lent` is restored exclusively with 0 leaks.
    let _serial = TEST_LOCK.lock().unwrap();
    let (_, denim_base) = init_arenas();
    ensure_grown(51, 8);
    assert_eq!(service_memory::hole_range(51, denim_base, 8, true), program_memory::OK);
    reset_counters();

    let va_lent = denim_base + 2 * 4096;
    let f_lent = service_memory::frame(51, va_lent).unwrap();
    let present_before = service_memory::present(51);
    let live_before = program_frames::LIVE_FRAMES.lock().unwrap().len();

    let in_post_cas_lent = Arc::new(Barrier::new(2));
    let refill_done = Arc::new(Barrier::new(2));
    let b_enter = Arc::clone(&in_post_cas_lent);
    let b_done = Arc::clone(&refill_done);
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_hook = Arc::clone(&calls);

    *app_resources::LENT_HOOK.lock().unwrap() = Some(Box::new(move |_pd, _f| {
        let n = calls_hook.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            // Pre-check sees not-yet-lent so drain proceeds to CAS `old -> DRAINING`.
            Some(false)
        } else {
            // Post-CAS check: pause while leaf holds `DRAINING` so thread 2 races `fill=true`.
            b_enter.wait();
            b_done.wait();
            Some(true)
        }
    }));

    let t1 = std::thread::spawn(move || service_memory::hole(51, va_lent, false));
    in_post_cas_lent.wait();
    // Leaf is `DRAINING` right now: concurrent refill MUST be denied and leak 0 frames!
    let r2 = service_memory::hole(51, va_lent, true);
    refill_done.wait();
    let r1 = t1.join().unwrap();
    *app_resources::LENT_HOOK.lock().unwrap() = None;

    assert_eq!(calls.load(Ordering::SeqCst), 2, "must exercise both pre-check and post-CAS lent()");
    assert_eq!(r1, program_memory::DENIED, "drain must refuse lent frame");
    assert_eq!(r2, program_memory::DENIED, "refill during DRAINING must be denied");
    assert_eq!(service_memory::frame(51, va_lent), Some(f_lent), "f_lent must remain mapped");
    assert_eq!(service_memory::present(51), present_before, "present() must stay unchanged");
    assert_eq!(program_frames::LIVE_FRAMES.lock().unwrap().len(), live_before, "0 leaked frames");
    assert_eq!(FLUSH_CALLS.load(Ordering::SeqCst), 0);
    assert!(program_frames::DOUBLE_FREES.lock().unwrap().is_empty());
}

#[test]
fn pre_flush_concurrent_refill_blocked_until_shootdown_completes() {
    // Barrier inside `smp::tlb::flush_pages()` while thread 2 attempts `hole(pd, va, true)`:
    // `DRAINING` MUST stay in the leaf until `flush_pages` finishes so no core sees stale TLB + `f_new`.
    let _serial = TEST_LOCK.lock().unwrap();
    let (base, _) = init_arenas();
    ensure_grown(11, 8);
    assert_eq!(service_memory::hole_range(11, base, 8, true), program_memory::OK);
    reset_counters();

    let va = base + 4096;
    let f_old = service_memory::frame(11, va).unwrap();
    let present_before = service_memory::present(11);
    let live_before = program_frames::LIVE_FRAMES.lock().unwrap().len();

    let in_flush = Arc::new(Barrier::new(2));
    let refill_done = Arc::new(Barrier::new(2));
    let b_enter = Arc::clone(&in_flush);
    let b_done = Arc::clone(&refill_done);

    *smp::tlb::FLUSH_HOOK.lock().unwrap() = Some(Box::new(move || {
        b_enter.wait();
        b_done.wait();
    }));

    let t1 = std::thread::spawn(move || service_memory::hole(11, va, false));
    in_flush.wait();
    // Inside `flush_pages` (shootdown NOT yet complete): refill MUST NOT map `f_new`!
    let r2_during = service_memory::hole(11, va, true);
    assert_eq!(r2_during, program_memory::DENIED, "refill must be blocked before flush_pages completes");
    assert!(service_memory::frame(11, va).is_none(), "leaf must not be present while draining");
    refill_done.wait();
    let r1 = t1.join().unwrap();

    assert_eq!(r1, program_memory::OK);
    assert_eq!(service_memory::present(11), present_before - 1);
    assert_eq!(program_frames::LIVE_FRAMES.lock().unwrap().len(), live_before - 1);
    assert!(program_frames::FREED_LOG.lock().unwrap().iter().any(|&(f, _)| f == f_old));

    // Now that `flush_pages` completed and released `DRAINING -> 0`, refill succeeds cleanly.
    assert_eq!(service_memory::hole(11, va, true), program_memory::OK);
    let f_new = service_memory::frame(11, va).unwrap();
    assert_ne!(f_new, f_old);
    assert_eq!(service_memory::present(11), present_before);
    assert_eq!(program_frames::LIVE_FRAMES.lock().unwrap().len(), live_before);
    assert!(program_frames::DOUBLE_FREES.lock().unwrap().is_empty());
}

#[test]
fn hole_range_512_fires_chunked_flushes_outside_arenas_lock() {
    let _serial = TEST_LOCK.lock().unwrap();
    let (base, _) = init_arenas();
    ensure_grown(11, 512);
    assert_eq!(service_memory::hole_range(11, base, 512, true), program_memory::OK);
    reset_counters();

    let epoch_before = FLUSH_EPOCH.load(Ordering::SeqCst);
    // Route via Files self-only DECOMMIT entry point too!
    let reply = service_memory::decommit(11, program_memory::DECOMMIT << 56, base, 512).unwrap();
    assert_eq!(reply, [program_memory::OK, 0, 0]);
    assert_eq!(core::mem::size_of::<[(u64, u64); 64]>(), 1024, "CHUNK=64 keeps stack buffer to 1 KiB");
    assert_eq!(FLUSH_CALLS.load(Ordering::SeqCst), 8, "512 pages / CHUNK(64) = 8 batched flushes");
    assert_eq!(FLUSH_LAST_COUNT.load(Ordering::SeqCst), 64);
    assert_eq!(FLUSH_IPIS.load(Ordering::SeqCst), 8, "8 chunks of 64 collapse to 8 EVERYTHING IPIs, never 512");
    assert_eq!(service_memory::present(11), 0);

    {
        let log = program_frames::FREED_LOG.lock().unwrap();
        assert_eq!(log.len(), 512);
        assert!(log.iter().all(|&(_, ep)| ep > epoch_before), "every frame must be freed strictly AFTER flush_pages");
    }
    assert!(program_frames::DOUBLE_FREES.lock().unwrap().is_empty());

    // Small range (<= BATCH = 8): 4 pages -> 1 `flush_pages` call with exact 4 VAs.
    assert_eq!(service_memory::hole_range(11, base, 4, true), program_memory::OK);
    reset_counters();
    assert_eq!(service_memory::hole_range(11, base, 4, false), program_memory::OK);
    assert_eq!(FLUSH_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(FLUSH_IPIS.load(Ordering::SeqCst), 4);
    assert_eq!(
        *FLUSH_LAST_VAS.lock().unwrap(),
        vec![base, base + 4096, base + 8192, base + 12288]
    );
}

#[test]
fn multi_chunk_2048_pages_zero_heap_allocs_and_strict_flush_order() {
    let _serial = TEST_LOCK.lock().unwrap();
    let (base, _) = init_arenas();
    ensure_grown(11, 2048);
    assert_eq!(service_memory::hole_range(11, base, 2048, true), program_memory::OK);
    reset_counters();
    // Pre-reserve test harness's FREED_LOG so any heap allocation observed comes strictly from `service_memory`.
    program_frames::FREED_LOG.lock().unwrap().reserve(4096);

    // 1. `hole_range(2048)` across 32 stack chunks of 64 pages (1 KiB): 0 heap allocs, 32 EVERYTHING IPIs.
    let e0 = FLUSH_EPOCH.load(Ordering::SeqCst);
    let allocs_before = ALLOC_CALLS.load(Ordering::SeqCst);
    assert_eq!(service_memory::hole_range(11, base, 2048, false), program_memory::OK);
    let allocs_after = ALLOC_CALLS.load(Ordering::SeqCst);

    assert_eq!(allocs_after, allocs_before, "drain_range must perform ZERO heap allocations");
    assert_eq!(FLUSH_CALLS.load(Ordering::SeqCst), 32, "2048 pages / CHUNK(64) = 32 batched flushes");
    assert_eq!(FLUSH_IPIS.load(Ordering::SeqCst), 32, "32 chunks collapse to 32 EVERYTHING IPIs");
    assert_eq!(service_memory::present(11), 0);
    {
        let log = program_frames::FREED_LOG.lock().unwrap();
        assert_eq!(log.len(), 2048);
        for chunk in 0..32usize {
            let expected_epoch = e0 + chunk + 1;
            for &(_, ep) in &log[chunk * 64..(chunk + 1) * 64] {
                assert_eq!(ep, expected_epoch, "every frame in chunk {chunk} must be freed strictly after its chunk's flush_pages");
            }
        }
    }
    assert!(program_frames::DOUBLE_FREES.lock().unwrap().is_empty());

    // 2. Refill all 2048 pages and verify `empty(11)` also does 0 heap allocs and reclaims all 2048.
    assert_eq!(service_memory::hole_range(11, base, 2048, true), program_memory::OK);
    reset_counters();
    let e1 = FLUSH_EPOCH.load(Ordering::SeqCst);
    let allocs_before = ALLOC_CALLS.load(Ordering::SeqCst);
    assert_eq!(service_memory::empty(11), 2048);
    let allocs_after = ALLOC_CALLS.load(Ordering::SeqCst);

    assert_eq!(allocs_after, allocs_before, "empty() must perform ZERO heap allocations");
    assert_eq!(FLUSH_CALLS.load(Ordering::SeqCst), 32);
    assert_eq!(FLUSH_IPIS.load(Ordering::SeqCst), 32);
    assert_eq!(service_memory::present(11), 0);
    {
        let log = program_frames::FREED_LOG.lock().unwrap();
        assert_eq!(log.len(), 2048);
        for chunk in 0..32usize {
            let expected_epoch = e1 + chunk + 1;
            for &(_, ep) in &log[chunk * 64..(chunk + 1) * 64] {
                assert_eq!(ep, expected_epoch);
            }
        }
    }
    assert!(program_frames::DOUBLE_FREES.lock().unwrap().is_empty());
}

#[test]
fn rejects_out_of_arena_cross_pd_misaligned_zero_and_overflow_ranges() {
    let _serial = TEST_LOCK.lock().unwrap();
    let (files_base, denim_base) = init_arenas();
    ensure_grown(11, 16);
    ensure_grown(51, 16);
    assert_eq!(service_memory::hole_range(11, files_base, 16, true), program_memory::OK);
    assert_eq!(service_memory::hole_range(51, denim_base, 16, true), program_memory::OK);
    reset_counters();

    let files_grown = service_memory::grow(11, 0).unwrap()[2];
    let denim_present_before = service_memory::present(51);

    // Unknown PD (no arena) -> DENIED
    assert_eq!(service_memory::hole_range(99, files_base, 1, false), program_memory::DENIED);
    // Zero pages -> INVALID
    assert_eq!(service_memory::hole_range(11, files_base, 0, false), program_memory::INVALID);
    // Misaligned VA -> INVALID
    assert_eq!(service_memory::hole_range(11, files_base + 1, 1, false), program_memory::INVALID);
    // Below arena base -> INVALID
    assert_eq!(service_memory::hole_range(11, files_base - 4096, 1, false), program_memory::INVALID);
    // Beyond grown mark (even within reserved capacity) -> INVALID
    assert_eq!(service_memory::hole_range(11, files_base + files_grown * 4096, 1, false), program_memory::INVALID);
    assert_eq!(service_memory::hole_range(11, files_base, files_grown + 1, false), program_memory::INVALID);
    // Arithmetic overflow on pages * 4096 or va + bytes -> INVALID
    assert_eq!(service_memory::hole_range(11, files_base, u64::MAX / 4096 + 1, false), program_memory::INVALID);
    assert_eq!(service_memory::hole_range(11, u64::MAX - 4095, 2, false), program_memory::INVALID);

    // Cross-PD decommit: PD 11 targeting PD 51's arena VA -> INVALID, Denim untouched!
    assert_eq!(service_memory::hole_range(11, denim_base, 1, false), program_memory::INVALID);
    assert_eq!(
        service_memory::decommit(11, program_memory::DECOMMIT << 56, denim_base, 1),
        Some([program_memory::INVALID, 0, 0])
    );
    assert_eq!(service_memory::present(51), denim_present_before);

    // Non-Files PDs and malformed `rdi` are refused by `decommit()` (`None` -> falls through to `lazy()` -> DENIED).
    assert_eq!(service_memory::decommit(51, program_memory::DECOMMIT << 56, denim_base, 1), None);
    assert_eq!(service_memory::decommit(13, program_memory::DECOMMIT << 56, files_base, 1), None);
    assert_eq!(service_memory::decommit(11, (program_memory::DECOMMIT << 56) | 1, files_base, 1), None);
    assert_eq!(service_memory::decommit(11, program_memory::RESERVE << 56, files_base, 1), None);
    assert_eq!(FLUSH_CALLS.load(Ordering::SeqCst), 0);
    assert!(program_frames::FREED_LOG.lock().unwrap().is_empty());
}

#[test]
fn failing_mutant_non_atomic_hole_demonstrates_double_free() {
    // Models the old pre-fix `read_volatile` + `store(0)` sequence with deterministic
    // interleaving, proving why non-CAS hole reclamation caused double-free / frame-UAF.
    let leaf = Arc::new(AtomicU64::new(0xDEAD_0000 | 7));
    let frees = Arc::new(std::sync::Mutex::new(Vec::<u64>::new()));
    let barrier = Arc::new(Barrier::new(2));

    let run_mutant = |leaf: Arc<AtomicU64>, frees: Arc<std::sync::Mutex<Vec<u64>>>, b: Arc<Barrier>| {
        let old = leaf.load(Ordering::Relaxed); // old non-atomic `read_volatile`
        b.wait(); // both cores read `old` before either stores 0
        if old & 1 != 0 {
            leaf.store(0, Ordering::SeqCst); // old blind `store(0)`
            frees.lock().unwrap().push(old & app_resource_state::PHYSICAL_MASK);
        }
    };

    let t1 = {
        let (l, f, b) = (Arc::clone(&leaf), Arc::clone(&frees), Arc::clone(&barrier));
        std::thread::spawn(move || run_mutant(l, f, b))
    };
    run_mutant(Arc::clone(&leaf), Arc::clone(&frees), Arc::clone(&barrier));
    t1.join().unwrap();

    // The non-CAS mutant DOES double-free the exact same frame!
    assert_eq!(*frees.lock().unwrap(), vec![0xDEAD_0000, 0xDEAD_0000]);

    // Now prove the CAS fix strictly prevents it under the exact same rendezvous.
    leaf.store(0xDEAD_0000 | 7, Ordering::SeqCst);
    frees.lock().unwrap().clear();
    let run_cas = |leaf: Arc<AtomicU64>, frees: Arc<std::sync::Mutex<Vec<u64>>>, b: Arc<Barrier>| {
        let old = leaf.load(Ordering::Acquire);
        b.wait();
        if old & 1 != 0 && leaf.compare_exchange(old, 1 << 9, Ordering::SeqCst, Ordering::Acquire).is_ok() {
            frees.lock().unwrap().push(old & app_resource_state::PHYSICAL_MASK);
        }
    };
    let t2 = {
        let (l, f, b) = (Arc::clone(&leaf), Arc::clone(&frees), Arc::clone(&barrier));
        std::thread::spawn(move || run_cas(l, f, b))
    };
    run_cas(Arc::clone(&leaf), Arc::clone(&frees), Arc::clone(&barrier));
    t2.join().unwrap();
    assert_eq!(*frees.lock().unwrap(), vec![0xDEAD_0000], "CAS strictly guarantees single winner");
}
