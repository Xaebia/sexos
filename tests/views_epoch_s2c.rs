// SPDX-License-Identifier: GPL-3.0-only
//! Standalone host verification for Kintsugi Seam 7 Slice 1 (S2-C):
//! 1. Lazy Per-View Epoch (`VIEW_EPOCH[V]` + `VIEW_ACTIVE_CORES[V]` >64 cores)
//!    vs synchronous `views::close()` shootdown invariant.
//! 2. Per-Core Lock-Free Frame Magazine (batch refill/drain, low-memory bypass &
//!    reclaim when `available() < FLOOR * 2`, double-free guard, frame conservation).
//! 3. View-Aware Work Stealing eligibility, affinity (`depth >= 2`), and pinning
//!    invariants (cores 0/1 and non-Program services strictly un-stolen).
//!
//! Compile & run:
//!   rustc --edition=2021 --test tests/views_epoch_s2c.rs -o /tmp/amok-s2c/views_epoch_s2c
//!   /tmp/amok-s2c/views_epoch_s2c

#[allow(dead_code)]
#[path = "../crates/sex-kernel-rules/src/views_rules.rs"]
mod views_rules;

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use views_rules::{cr3, NOFLUSH};

// ─────────────────────────────────────────────────────────────────────────────
// 1. Model of Lazy Per-View Epochs + Active-Core Bitmask (256 cores, 4x u64)
// ─────────────────────────────────────────────────────────────────────────────

const VIEWS: usize = 16;
const CORES: usize = 256;
const ACTIVE_WORDS: usize = CORES / 64;

struct ViewEpochModel {
    view_epoch: [AtomicU64; VIEWS],
    view_active_cores: [[AtomicU64; ACTIVE_WORDS]; VIEWS],
    local_epoch: [[AtomicU64; VIEWS]; CORES],
    active_view: [AtomicU8; CORES],
    stale_bits: [AtomicU64; CORES],
    cr3_val: [AtomicU64; CORES],
    roots: [u64; VIEWS],
    ipi_flushes: AtomicU64,
    local_flushes: AtomicU64,
    lazy_no_ipi_opens: AtomicU64,
    cr3_noflush_hits: AtomicU64,
    cr3_flush_loads: AtomicU64,
}

impl ViewEpochModel {
    fn new() -> Self {
        let mut roots = [0u64; VIEWS];
        for v in 0..VIEWS {
            roots[v] = ((v as u64) + 1) * 0x1000_0000;
        }
        Self {
            view_epoch: [const { AtomicU64::new(0) }; VIEWS],
            view_active_cores: [const { [const { AtomicU64::new(0) }; ACTIVE_WORDS] }; VIEWS],
            local_epoch: [const { [const { AtomicU64::new(0) }; VIEWS] }; CORES],
            active_view: [const { AtomicU8::new(u8::MAX) }; CORES],
            stale_bits: [const { AtomicU64::new(!0) }; CORES],
            cr3_val: [const { AtomicU64::new(0x1000_0000) }; CORES],
            roots,
            ipi_flushes: AtomicU64::new(0),
            local_flushes: AtomicU64::new(0),
            lazy_no_ipi_opens: AtomicU64::new(0),
            cr3_noflush_hits: AtomicU64::new(0),
            cr3_flush_loads: AtomicU64::new(0),
        }
    }

    fn is_core_active_in(&self, view: usize, core: usize) -> bool {
        (self.view_active_cores[view][core / 64].load(Ordering::SeqCst) & (1u64 << (core & 63))) != 0
    }

    /// Mirrors `views::enter(view)` on `core` with PCID enabled.
    /// Returns `(did_load_cr3, flushed_tlb)`.
    fn enter(&self, core: usize, view: usize) -> (bool, bool) {
        let cur = self.active_view[core].load(Ordering::Relaxed) as usize;
        if cur != view {
            if cur < VIEWS {
                self.view_active_cores[cur][core / 64]
                    .fetch_and(!(1u64 << (core & 63)), Ordering::Release);
            }
            self.view_active_cores[view][core / 64]
                .fetch_or(1u64 << (core & 63), Ordering::SeqCst);
            self.active_view[core].store(view as u8, Ordering::Relaxed);
        }
        let ep = self.view_epoch[view].load(Ordering::SeqCst);
        let epoch_stale = self.local_epoch[core][view].load(Ordering::Relaxed) != ep;
        let root = self.roots[view];
        if !epoch_stale && (cur == view || (cur >= VIEWS && view == 0)) {
            return (false, false);
        }
        let stale_bit =
            self.stale_bits[core].fetch_and(!(1u64 << view), Ordering::AcqRel) & (1u64 << view) != 0;
        let stale = stale_bit || epoch_stale;
        let next_cr3 = cr3(root, view, true, stale);
        let flushed = (next_cr3 & NOFLUSH) == 0;
        // Hardware CR3 never stores write-only bit 63 (NOFLUSH).
        self.cr3_val[core].store(next_cr3 & !NOFLUSH, Ordering::Relaxed);
        self.local_epoch[core][view].store(ep, Ordering::Relaxed);
        if flushed {
            self.cr3_flush_loads.fetch_add(1, Ordering::Relaxed);
        } else {
            self.cr3_noflush_hits.fetch_add(1, Ordering::Relaxed);
        }
        (true, flushed)
    }

    /// Mirrors `views::flush_open(view)` on permission UPGRADE (!USER -> USER).
    /// Returns true if a remote shootdown IPI was required.
    fn flush_open(&self, caller_core: usize, view: usize) -> bool {
        assert!(view != 0 && view < VIEWS);
        let ep = self.view_epoch[view].fetch_add(1, Ordering::SeqCst).wrapping_add(1);
        let remote = self.view_active_cores[view].iter().enumerate().any(|(w, slot)| {
            let bits = slot.load(Ordering::SeqCst);
            (if w == caller_core / 64 { bits & !(1u64 << (caller_core & 63)) } else { bits }) != 0
        });
        if remote {
            self.ipi_flushes.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            self.lazy_no_ipi_opens.fetch_add(1, Ordering::Relaxed);
            if self.active_view[caller_core].load(Ordering::Relaxed) as usize == view {
                self.local_flushes.fetch_add(1, Ordering::Relaxed);
                self.local_epoch[caller_core][view].store(ep, Ordering::Relaxed);
            }
            false
        }
    }

    /// Mirrors `views::s3_reset_core()` after S3 trampoline loads `ROOT[0]` with `CR4.PCID = 0`.
    fn s3_reset_core(&self, core: usize) {
        self.cr3_val[core].store(self.roots[0], Ordering::Relaxed);
        let old = self.active_view[core].swap(u8::MAX, Ordering::Relaxed) as usize;
        if old < VIEWS {
            self.view_active_cores[old][core / 64]
                .fetch_and(!(1u64 << (core & 63)), Ordering::Release);
        }
        self.stale_bits[core].store(!0, Ordering::Release);
        for slot in &self.local_epoch[core] {
            slot.store(0, Ordering::Relaxed);
        }
    }

    /// Mirrors `views::close()` on permission DOWNGRADE (USER -> !USER):
    /// MUST ALWAYS perform synchronous shootdown regardless of active cores.
    fn flush_close_sync(&self) {
        self.ipi_flushes.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn epoch_upgrade_zero_ipi_when_no_remote_core_active() {
    let m = ViewEpochModel::new();
    // Core 2 enters view 3 (first entry flushes because STALE bit is set).
    assert_eq!(m.enter(2, 3), (true, true));
    assert!(m.is_core_active_in(3, 2));
    // Core 2 opens a span in its OWN view 3: zero IPIs, local flush only.
    assert!(!m.flush_open(2, 3));
    assert_eq!(m.ipi_flushes.load(Ordering::Relaxed), 0);
    assert_eq!(m.local_flushes.load(Ordering::Relaxed), 1);
    assert_eq!(m.lazy_no_ipi_opens.load(Ordering::Relaxed), 1);
    // Core 2 re-enters view 3 with matching epoch -> fast-path skip!
    assert_eq!(m.enter(2, 3), (false, false));

    // Core 70 (>64 core!) enters view 3 later: MUST see epoch mismatch and clear NOFLUSH!
    m.stale_bits[70].store(0, Ordering::Relaxed); // Isolate epoch check from STALE bits
    let (loaded, flushed) = m.enter(70, 3);
    assert!(loaded && flushed, "core >64 entering upgraded view must clear NOFLUSH");
    assert!(m.is_core_active_in(3, 70));
    // Second switch to view 0 and back to view 3 with no new open -> NOFLUSH kept!
    assert_eq!(m.enter(70, 0), (true, false));
    assert!(!m.is_core_active_in(3, 70));
    assert!(m.is_core_active_in(0, 70));
    assert_eq!(m.enter(70, 3), (true, false));
}

#[test]
fn epoch_upgrade_triggers_ipi_only_when_remote_core_is_active_including_above_64() {
    let m = ViewEpochModel::new();
    // Core 199 (word 3, bit 7) is actively running view 5.
    m.enter(199, 5);
    assert!(m.is_core_active_in(5, 199));
    // Core 2 opens span in view 5 while core 199 is in view 5 -> MUST shoot down!
    assert!(m.flush_open(2, 5));
    assert_eq!(m.ipi_flushes.load(Ordering::Relaxed), 1);

    // Core 199 switches away to view 0 -> bit 199 cleared from view 5.
    m.enter(199, 0);
    assert!(!m.is_core_active_in(5, 199));
    // Now core 2 opens another span in view 5 -> ZERO IPIs!
    assert!(!m.flush_open(2, 5));
    assert_eq!(m.ipi_flushes.load(Ordering::Relaxed), 1);
    // When core 199 later returns to view 5, epoch mismatch forces NOFLUSH=0 flush!
    m.stale_bits[199].store(0, Ordering::Relaxed);
    assert_eq!(m.enter(199, 5), (true, true));
}

#[test]
fn epoch_wraparound_never_skips_flush() {
    let m = ViewEpochModel::new();
    m.stale_bits[3].store(0, Ordering::Relaxed);
    m.view_epoch[4].store(u64::MAX, Ordering::SeqCst);
    m.local_epoch[3][4].store(u64::MAX, Ordering::Relaxed);
    assert_eq!(m.enter(3, 4), (true, false));
    m.enter(3, 0);
    // Wrap u64::MAX -> 0 on upgrade!
    assert!(!m.flush_open(2, 4));
    assert_eq!(m.view_epoch[4].load(Ordering::SeqCst), 0);
    // Core 3's local_epoch is u64::MAX != 0 -> MUST flush (NOFLUSH=0)!
    assert_eq!(m.enter(3, 4), (true, true));
}

#[test]
fn downgrade_close_always_runs_synchronous_shootdown_even_with_zero_active_cores() {
    let m = ViewEpochModel::new();
    // Even with zero cores active in any view, close() MUST synchronously shoot down.
    for v in 0..VIEWS {
        assert_eq!(m.view_active_cores[v][0].load(Ordering::SeqCst), 0);
    }
    m.flush_close_sync();
    assert_eq!(m.ipi_flushes.load(Ordering::Relaxed), 1);
}

#[test]
fn kernel_source_preserves_sync_close_lazy_open_mag_and_steal_guards() {
    let views = std::fs::read_to_string("kernel/src/views.rs").expect("read views.rs");
    let tenancy = std::fs::read_to_string("kernel/src/program_tenancy.rs").expect("read program_tenancy.rs");
    let frames = std::fs::read_to_string("kernel/src/program_frames.rs").expect("read program_frames.rs");
    let sched = std::fs::read_to_string("kernel/src/scheduler.rs").expect("read scheduler.rs");

    let close_body = views.split("pub fn close(").nth(1).unwrap().split("pub fn mirror(").next().unwrap();
    assert!(close_body.contains("flush_everywhere()"), "views::close MUST keep synchronous flush_everywhere()");
    assert!(views.contains("ACTIVE_WORDS: usize = CORES / 64"), "VIEW_ACTIVE_CORES must handle >64 cores");
    assert!(views.contains("pub fn flush_open("), "views::flush_open must exist");
    assert!(views.contains("VIEW_EPOCH[view].load(SC)"), "Dekker enter must load VIEW_EPOCH with SeqCst");
    assert!(tenancy.contains("views::flush_open(view)"), "program_tenancy upgrade path must call views::flush_open");
    assert!(frames.contains("LOW_WATER: u64 = FLOOR * 2"), "magazine low-mem threshold must be FLOOR * 2");
    assert!(frames.contains("CACHED_STATE: u8 = 2"), "magazine must track global PageMetadata::state");
    assert!(frames.contains("PROGRAM_FRAME_DOUBLE_FREE"), "magazine must enforce global double-free guard");
    assert!(sched.contains("App::Program") && sched.contains("if d == 0 || (d == 1 && !(idle && v.runs_ready()))"), "steal must restrict to App::Program, and only an idle core takes a last task, from behind a ready one");
    assert!(sched.contains("core >= 2 && !INTERACTIVE_DOMAINS.contains(&pd) &&"), "the focused program's threads must be able to move");
    assert!(sched.contains("crate::views::enter(0);"), "idle_core should clear active view bit via views::enter(0)");
}

#[test]
fn s3_reset_core_forces_slow_path_reload_and_pcid0_entered_bit_set() {
    let m = ViewEpochModel::new();
    // Core 2 enters view 5, then fast-paths a repeat entry.
    assert_eq!(m.enter(2, 5), (true, true));
    assert_eq!(m.cr3_val[2].load(Ordering::Relaxed), cr3(m.roots[5], 5, true, true));
    assert_eq!(m.enter(2, 5), (false, false));
    assert!(m.is_core_active_in(5, 2));

    // S3 wake: trampoline loads ROOT[0] with CR4.PCID=0 and calls s3_reset_core().
    m.s3_reset_core(2);
    assert!(!m.is_core_active_in(5, 2), "s3_reset_core must clear old VIEW_ACTIVE_CORES bit");
    assert_eq!(m.active_view[2].load(Ordering::Relaxed), u8::MAX);
    assert_eq!(m.cr3_val[2].load(Ordering::Relaxed), m.roots[0]);

    // Next enter(5) MUST take slow path, reload ROOT[5] | 5, and flush TLB.
    assert_eq!(m.enter(2, 5), (true, true));
    assert_eq!(m.cr3_val[2].load(Ordering::Relaxed), cr3(m.roots[5], 5, true, true));
    assert_eq!(m.enter(2, 5), (false, false));

    // Also cover S3 wake -> idle enter(0) -> enter(5): must still reload ROOT[5] | 5 and flush.
    m.s3_reset_core(2);
    assert_eq!(m.enter(2, 0), (false, false));
    assert_eq!(m.enter(2, 5), (true, true));
    assert_eq!(m.cr3_val[2].load(Ordering::Relaxed), cr3(m.roots[5], 5, true, true));

    // P1 INVPCID check: entered initialized to 1 (bit 0) so PCID 0 is always invalidated when in view != 0.
    assert_eq!(views_rules::invpcid_views(1 | (1 << 5), 5), 1);

    // Source wiring checks for S3 reset (AP + BSP) and PCID-0 entered init.
    let views = std::fs::read_to_string("kernel/src/views.rs").expect("read views.rs");
    let smp = std::fs::read_to_string("kernel/src/smp.rs").expect("read smp.rs");
    let acpi = std::fs::read_to_string("kernel/src/hal/acpi.rs").expect("read acpi.rs");
    assert!(views.contains("entered: AtomicU64::new(1)"), "CoreState::entered must initialize bit 0");
    assert!(views.contains("pub fn s3_reset_core()"), "views::s3_reset_core() must exist");
    let ap_s3 = smp.split("fn ap_s3_entry(").nth(1).unwrap().split("pub fn s3_reset_aps(").next().unwrap();
    assert!(ap_s3.contains("crate::views::s3_reset_core();"), "ap_s3_entry must reset per-core view state");
    let bsp_s3 = acpi.split("fn s3_enter_and_resume(").nth(1).unwrap().split("core::arch::global_asm!").next().unwrap();
    assert!(bsp_s3.contains("Cr4::write(saved_cr4)"), "BSP S3 resume must restore pre-sleep CR4 (with PCID)");
}

#[test]
fn dekker_concurrent_open_vs_enter_never_misses_both_ipi_and_epoch_flush() {
    let m = Arc::new(ViewEpochModel::new());
    let m2 = Arc::clone(&m);
    let view = 2usize;
    let iters = 10_000usize;
    // Thread 1 (core 75 > 64): repeatedly leaves and re-enters `view` (resetting STALE bit
    // so only epoch_stale or remote IPI can catch an upgrade).
    let t1 = std::thread::spawn(move || {
        let mut misses = 0usize;
        for _ in 0..iters {
            m2.enter(75, 0);
            m2.stale_bits[75].store(0, Ordering::Relaxed);
            let before_ep = m2.view_epoch[view].load(Ordering::SeqCst);
            let (_loaded, flushed) = m2.enter(75, view);
            let local_ep = m2.local_epoch[75][view].load(Ordering::Relaxed);
            // If epoch advanced before our enter loaded it, we MUST have flushed!
            if local_ep > before_ep && !flushed {
                misses += 1;
            }
        }
        misses
    });
    // Thread 2 (core 2): repeatedly opens spans in `view`.
    for _ in 0..iters {
        let _ = m.flush_open(2, view);
    }
    assert_eq!(t1.join().unwrap(), 0, "enter must never advance local_epoch without flushing");
}

#[test]
fn concurrent_four_core_magazine_conserves_every_frame_without_duplicates() {
    let pool = Arc::new(FramePool::new(320));
    let mut handles = Vec::new();
    for core in 0..4usize {
        let p = Arc::clone(&pool);
        handles.push(std::thread::spawn(move || {
            let mut local = Vec::new();
            for round in 0..500u64 {
                // Burst take into low memory and return.
                for _ in 0..16 {
                    if let Some(f) = p.take(core, FLOOR) {
                        local.push(f);
                    }
                }
                let keep = (round as usize) % 5;
                while local.len() > keep {
                    let f = local.pop().unwrap();
                    p.give(core, f);
                }
            }
            for f in local {
                p.give(core, f);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(pool.lent.load(Ordering::Relaxed), 0);
    assert_eq!(
        pool.buddy.free_frames() + pool.cached.load(Ordering::Relaxed),
        320,
        "exact frame conservation across 4 concurrent cores"
    );
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. Model of Per-Core Lock-Free Frame Magazine (refill/drain/low-mem/double-free)
// ─────────────────────────────────────────────────────────────────────────────

const FLOOR: u64 = 64;
const LOW_WATER: u64 = FLOOR * 2;
const MAG_CAP: usize = 64;
const MAG_BATCH: usize = 32;

const CACHED_STATE: u8 = 2;

struct FakeBuddy {
    free: Mutex<Vec<u64>>,
    free_count: AtomicU64,
    meta_state: Vec<AtomicU8>, // 0 = in-use, 1 = buddy FREE, 2 = CACHED in magazine
}

impl FakeBuddy {
    fn new(total_frames: usize) -> Self {
        let mut v = Vec::with_capacity(total_frames);
        let mut meta = Vec::with_capacity(total_frames + 1);
        meta.push(AtomicU8::new(0));
        for i in 1..=total_frames {
            v.push((i as u64) * 4096);
            meta.push(AtomicU8::new(1));
        }
        Self { free: Mutex::new(v), free_count: AtomicU64::new(total_frames as u64), meta_state: meta }
    }
    fn free_frames(&self) -> u64 { self.free_count.load(Ordering::Relaxed) }
    fn set_cached(&self, frame: u64, on: bool) {
        let idx = (frame / 4096) as usize;
        let st = &self.meta_state[idx];
        let ok = if on {
            st.compare_exchange(0, CACHED_STATE, Ordering::AcqRel, Ordering::Acquire).is_ok()
        } else {
            st.swap(0, Ordering::AcqRel) == CACHED_STATE
        };
        assert!(ok, "PROGRAM_FRAME_DOUBLE_FREE");
    }
    fn alloc(&self) -> Option<u64> {
        let mut g = self.free.lock().unwrap();
        let f = g.pop()?;
        let idx = (f / 4096) as usize;
        assert_eq!(self.meta_state[idx].swap(0, Ordering::AcqRel), 1, "BUDDY_ALLOC_NOT_FREE");
        self.free_count.fetch_sub(1, Ordering::Relaxed);
        Some(f)
    }
    fn free(&self, frame: u64) {
        let mut g = self.free.lock().unwrap();
        let idx = (frame / 4096) as usize;
        assert_eq!(self.meta_state[idx].swap(1, Ordering::AcqRel), 0, "BUDDY_DOUBLE_FREE");
        g.push(frame);
        self.free_count.fetch_add(1, Ordering::Relaxed);
    }
}

struct Mag {
    len: AtomicUsize,
    slots: [AtomicU64; MAG_CAP],
}
impl Mag {
    const fn new() -> Self {
        Self { len: AtomicUsize::new(0), slots: [const { AtomicU64::new(0) }; MAG_CAP] }
    }
    fn try_pop(&self, buddy: &FakeBuddy, cached: &AtomicU64) -> Option<u64> {
        let mut n = self.len.load(Ordering::Relaxed).min(MAG_CAP);
        while n > 0 {
            n -= 1;
            let f = self.slots[n].swap(0, Ordering::AcqRel);
            if f != 0 {
                self.len.store(n, Ordering::Relaxed);
                cached.fetch_sub(1, Ordering::Relaxed);
                buddy.set_cached(f, false);
                return Some(f);
            }
        }
        self.len.store(0, Ordering::Relaxed);
        None
    }
    fn try_push(&self, frame: u64, cached: &AtomicU64) -> bool {
        let n = self.len.load(Ordering::Relaxed);
        if n >= MAG_CAP { return false; }
        cached.fetch_add(1, Ordering::Relaxed);
        if self.slots[n].compare_exchange(0, frame, Ordering::Release, Ordering::Relaxed).is_ok() {
            self.len.store(n + 1, Ordering::Relaxed);
            true
        } else {
            cached.fetch_sub(1, Ordering::Relaxed);
            false
        }
    }
    fn drain(&self, max_free: usize, own: bool, buddy: &FakeBuddy, cached: &AtomicU64) {
        let mut n = if own { self.len.load(Ordering::Relaxed).min(MAG_CAP) } else { MAG_CAP };
        let mut freed = 0;
        while n > 0 && freed < max_free {
            n -= 1;
            let f = self.slots[n].swap(0, Ordering::AcqRel);
            if f != 0 {
                cached.fetch_sub(1, Ordering::Relaxed);
                buddy.set_cached(f, false);
                buddy.free(f);
                freed += 1;
            }
        }
        if own { self.len.store(n, Ordering::Relaxed); }
    }
}

struct FramePool {
    buddy: FakeBuddy,
    mags: [Mag; 4],
    cached: AtomicU64,
    lent: AtomicU64,
}
impl FramePool {
    fn new(total: usize) -> Self {
        Self {
            buddy: FakeBuddy::new(total),
            mags: [const { Mag::new() }; 4],
            cached: AtomicU64::new(0),
            lent: AtomicU64::new(0),
        }
    }
    fn available(&self) -> u64 {
        (self.buddy.free_frames() + self.cached.load(Ordering::Relaxed)).saturating_sub(FLOOR)
    }
    fn low_mem(&self) -> bool {
        self.available() < LOW_WATER || self.buddy.free_frames() < LOW_WATER
    }
    fn take(&self, core: usize, floor: u64) -> Option<u64> {
        let mag = &self.mags[core];
        let hot = (!self.low_mem()).then_some(mag);
        let frame = if let Some(f) = hot.and_then(|m| m.try_pop(&self.buddy, &self.cached)) {
            f
        } else {
            if hot.is_none() { mag.drain(MAG_CAP, true, &self.buddy, &self.cached); }
            if self.buddy.free_frames() <= floor {
                for m in &self.mags { m.drain(MAG_CAP, false, &self.buddy, &self.cached); }
                if self.buddy.free_frames() <= floor { return None; }
            }
            let first = self.buddy.alloc()?;
            if !self.low_mem() {
                for _ in 1..MAG_BATCH {
                    if self.low_mem() { break; }
                    let Some(f) = self.buddy.alloc() else { break };
                    self.buddy.set_cached(f, true);
                    if !mag.try_push(f, &self.cached) {
                        self.buddy.set_cached(f, false);
                        self.buddy.free(f);
                        break;
                    }
                }
            }
            first
        };
        self.lent.fetch_add(1, Ordering::Relaxed);
        Some(frame)
    }
    fn give(&self, core: usize, frame: u64) {
        assert!(frame != 0 && frame & 0xFFF == 0, "PROGRAM_FRAME_BAD_ADDR");
        self.lent.fetch_sub(1, Ordering::Relaxed);
        self.buddy.set_cached(frame, true);
        let mag = &self.mags[core];
        let stored = if self.low_mem() {
            mag.drain(MAG_CAP, true, &self.buddy, &self.cached);
            false
        } else {
            if mag.len.load(Ordering::Relaxed) >= MAG_CAP {
                mag.drain(MAG_BATCH, true, &self.buddy, &self.cached);
            }
            mag.try_push(frame, &self.cached)
        };
        if !stored {
            self.buddy.set_cached(frame, false);
            self.buddy.free(frame);
        }
    }
}

#[test]
fn magazine_batch_refill_hot_pop_push_and_batch_drain() {
    let pool = FramePool::new(512);
    // First take refills MAG_BATCH (32): 1 returned + 31 cached in core 0's magazine!
    let f0 = pool.take(0, FLOOR).unwrap();
    assert_eq!(pool.mags[0].len.load(Ordering::Relaxed), MAG_BATCH - 1);
    assert_eq!(pool.cached.load(Ordering::Relaxed), (MAG_BATCH - 1) as u64);
    assert_eq!(pool.buddy.free_frames(), 512 - MAG_BATCH as u64);

    // Next 31 takes come directly from core 0's magazine with ZERO buddy calls!
    let buddy_before = pool.buddy.free_frames();
    let mut held = vec![f0];
    for _ in 0..(MAG_BATCH - 1) {
        held.push(pool.take(0, FLOOR).unwrap());
    }
    assert_eq!(pool.buddy.free_frames(), buddy_before, "hot pops must not touch buddy");
    assert_eq!(pool.mags[0].len.load(Ordering::Relaxed), 0);

    // Acquire 65 more frames, then give all 97 back -> triggers batch drain of 32 when hitting 64!
    for _ in 0..65 {
        held.push(pool.take(0, FLOOR).unwrap());
    }
    let unique: HashSet<u64> = held.iter().copied().collect();
    assert_eq!(unique.len(), held.len(), "every frame handed out must be unique");

    for f in held {
        pool.give(0, f);
    }
    assert_eq!(pool.lent.load(Ordering::Relaxed), 0);
    assert_eq!(pool.buddy.free_frames() + pool.cached.load(Ordering::Relaxed), 512, "exact frame conservation");
    assert!(pool.mags[0].len.load(Ordering::Relaxed) <= MAG_CAP);
}

#[test]
fn magazine_low_memory_bypass_and_remote_reclaim_respects_floor() {
    let pool = FramePool::new(260);
    // Core 1 caches 31 frames in its magazine while memory is plentiful.
    let f1 = pool.take(1, FLOOR).unwrap();
    assert_eq!(pool.mags[1].len.load(Ordering::Relaxed), MAG_BATCH - 1);

    // Core 0 allocates until hitting FLOOR (64): must bypass magazine below LOW_WATER
    // AND reclaim core 1's 31 cached frames before declaring OOM!
    let mut held = vec![f1];
    while let Some(f) = pool.take(0, FLOOR) {
        held.push(f);
    }
    // Total frames 260, FLOOR 64 -> must have lent exactly 260 - 64 = 196 frames!
    assert_eq!(held.len(), 260 - FLOOR as usize, "remote magazines must be reclaimed before OOM");
    assert_eq!(pool.cached.load(Ordering::Relaxed), 0);
    assert_eq!(pool.buddy.free_frames(), FLOOR);

    // Giving a frame back while below LOW_WATER bypasses magazine directly to buddy.
    let back = held.pop().unwrap();
    pool.give(0, back);
    assert_eq!(pool.cached.load(Ordering::Relaxed), 0);
    assert_eq!(pool.buddy.free_frames(), FLOOR + 1);

    // Return all remaining frames -> exact conservation.
    for f in held { pool.give(0, f); }
    assert_eq!(pool.buddy.free_frames() + pool.cached.load(Ordering::Relaxed), 260);
}

#[test]
#[should_panic(expected = "PROGRAM_FRAME_DOUBLE_FREE")]
fn magazine_double_free_guard_catches_duplicate_in_cache() {
    let pool = FramePool::new(512);
    let f = pool.take(0, FLOOR).unwrap();
    pool.give(0, f);
    // Second free while frame is still sitting in core 0's magazine MUST panic!
    pool.give(0, f);
}

#[test]
#[should_panic(expected = "PROGRAM_FRAME_DOUBLE_FREE")]
fn magazine_double_free_guard_catches_duplicate_even_at_capacity_boundary() {
    let pool = FramePool::new(512);
    let mut held = Vec::new();
    for _ in 0..MAG_CAP {
        held.push(pool.take(0, FLOOR).unwrap());
    }
    // Fill magazine completely (len == MAG_CAP = 64).
    let target = held[MAG_CAP - 1];
    for f in held { pool.give(0, f); }
    assert_eq!(pool.mags[0].len.load(Ordering::Relaxed), MAG_CAP);
    // Double-freeing a frame in the upper half [32..64] MUST panic BEFORE drain runs!
    pool.give(0, target);
}

#[test]
#[should_panic(expected = "PROGRAM_FRAME_DOUBLE_FREE")]
fn cross_core_double_free_panics_via_global_page_metadata_state() {
    let pool = FramePool::new(512);
    let f = pool.take(0, FLOOR).unwrap();
    // Core 0 returns `f` into core 0's magazine (state transitions 0 -> CACHED_STATE).
    pool.give(0, f);
    // Core 1 attempts to double-free the SAME frame `f` -> MUST panic O(1) across cores!
    pool.give(1, f);
}

#[test]
fn remote_reclaim_runs_even_when_available_high_and_buddy_at_floor() {
    // P0-3 & P1-3 regression: remote magazines hold frames while direct buddy allocations
    // drain buddy down to FLOOR; total available() is STILL >= LOW_WATER, local mag empty.
    let pool = FramePool::new(400);
    // Fill cores 1, 2, 3 magazines with cached frames (3 * 50 = 150 cached frames).
    let mut remote_held = Vec::new();
    for c in 1..=3 {
        for _ in 0..50 { remote_held.push((c, pool.take(c, FLOOR).unwrap())); }
    }
    for (c, f) in remote_held { pool.give(c, f); }
    assert!(pool.cached.load(Ordering::Relaxed) >= 128);
    // Simulate direct GLOBAL_ALLOCATOR.alloc() callers draining buddy right down to FLOOR!
    let mut direct = Vec::new();
    while pool.buddy.free_frames() > FLOOR {
        direct.push(pool.buddy.alloc().unwrap());
    }
    assert_eq!(pool.buddy.free_frames(), FLOOR);
    assert!(pool.available() >= LOW_WATER, "total available() still above LOW_WATER");
    assert_eq!(pool.mags[0].len.load(Ordering::Relaxed), 0, "local mag 0 is empty");

    // Core 0 takes a frame: MUST reclaim remote magazines and succeed!
    let f = pool.take(0, FLOOR).expect("remote reclaim must run before returning None");
    assert!(pool.buddy.free_frames() > FLOOR);

    // P1-3: if buddy.free_frames() < LOW_WATER, give() drains local magazine AND bypasses to buddy!
    while pool.buddy.free_frames() >= LOW_WATER {
        direct.push(pool.buddy.alloc().unwrap());
    }
    let before = pool.buddy.free_frames();
    let local_cached = pool.mags[0].len.load(Ordering::Relaxed) as u64;
    assert!(local_cached > 0, "core 0 refilled its magazine after remote reclaim");
    pool.give(0, f);
    assert_eq!(pool.mags[0].len.load(Ordering::Relaxed), 0, "give() must drain local magazine when buddy < LOW_WATER");
    assert_eq!(pool.buddy.free_frames(), before + local_cached + 1, "give() must return drained + given frames to buddy");

    for d in direct { pool.buddy.free(d); }
    assert_eq!(pool.buddy.free_frames() + pool.cached.load(Ordering::Relaxed), 400);
}

#[test]
fn qdepth_clamps_transient_wraparound_and_priority_inversion_blocks_steal() {
    let qdepth = |bottom: usize, top: usize| (bottom.wrapping_sub(top) as isize).max(0) as usize;
    assert_eq!(qdepth(10, 10), 0);
    assert_eq!(qdepth(10, 11), 0, "top transiently ahead of bottom must never wrap to usize::MAX");
    assert_eq!(qdepth(0, usize::MAX), 1, "normal wraparound of bottom past usize::MAX works");
    assert_eq!(qdepth(12, 10), 2);

    // P1-2 priority-inversion predicate: only steal if current is null, blocked, exited, or normal non-deadline.
    let allow_steal = |has_cur: bool, blocked: bool, exited: bool, is_normal: bool, deadline_us: u64| -> bool {
        !has_cur || blocked || exited || (is_normal && deadline_us == 0)
    };
    assert!(allow_steal(false, false, false, false, 0));
    assert!(allow_steal(true, true, false, false, 100));
    assert!(allow_steal(true, false, true, false, 100));
    assert!(allow_steal(true, false, false, true, 0));
    assert!(!allow_steal(true, false, false, false, 0), "running interactive task must not be preempted by steal");
    assert!(!allow_steal(true, false, false, true, 500), "running deadline task must not be preempted by steal");
}

// ─────────────────────────────────────────────────────────────────────────────
// 3. View-Aware Work Stealing Eligibility & Affinity Rules
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AppKind { KernelOrService, Record, Browser, Program }

fn stealable_pd(app: AppKind, is_interactive: bool, deadline_us: u64, home_core: u32) -> bool {
    deadline_us == 0
        && home_core >= 2
        && !is_interactive
        && app == AppKind::Program
}

struct MockCore {
    queue: Vec<(u32, u32)>, // (task_id, view)
    steal_view: u32,
    runs_ready: bool,
}

fn mock_attempt_steal(
    thief_core: u32,
    thief_view: u32,
    spare: u32,
    idle: bool,
    cores: &mut [MockCore],
) -> Option<(u32, u32)> {
    if spare < 2 || thief_core < 2 || thief_core >= 2 + spare {
        return None;
    }
    let mut best: Option<(usize, usize)> = None;
    for i in 0..spare.min(8) {
        let c = (2 + i) as usize;
        if c as u32 == thief_core { continue; }
        let d = cores[c].queue.len();
        if d == 0 || (d == 1 && !(idle && cores[c].runs_ready)) { continue; }
        if cores[c].steal_view == thief_view {
            return cores[c].queue.pop();
        } else if best.is_none_or(|(_, bd)| d > bd) {
            best = Some((c, d));
        }
    }
    best.and_then(|(c, _)| cores[c].queue.pop())
}

#[test]
fn steal_eligibility_excludes_services_records_interactive_deadline_and_cores_0_1() {
    assert!(stealable_pd(AppKind::Program, false, 0, 2));
    assert!(stealable_pd(AppKind::Program, false, 0, 7));
    assert!(!stealable_pd(AppKind::Program, false, 0, 0), "core 0 never stealable");
    assert!(!stealable_pd(AppKind::Program, false, 0, 1), "core 1 (guest) never stealable");
    assert!(!stealable_pd(AppKind::KernelOrService, false, 0, 2), "services stay pinned");
    assert!(!stealable_pd(AppKind::Record, false, 0, 2), "program records stay pinned");
    assert!(!stealable_pd(AppKind::Browser, false, 0, 2), "non-Program apps stay pinned");
    assert!(!stealable_pd(AppKind::Program, true, 0, 2), "interactive services stay pinned");
    assert!(!stealable_pd(AppKind::Program, false, 1000, 2), "deadline tasks stay pinned");
}

#[test]
fn view_aware_stealing_prefers_matching_view_and_respects_depth_ge_2() {
    let mut cores: Vec<MockCore> = (0..6)
        .map(|_| MockCore { queue: Vec::new(), steal_view: 0, runs_ready: false })
        .collect();
    // Core 2 has 4 tasks in view 9; core 3 has 2 tasks in view 5 (same view as thief core 4!).
    cores[2].queue = vec![(1, 9), (2, 9), (3, 9), (4, 9)];
    cores[2].steal_view = 9;
    cores[3].queue = vec![(10, 5), (11, 5)];
    cores[3].steal_view = 5;

    // Core 0 and core 1 MUST never steal.
    assert_eq!(mock_attempt_steal(0, 5, 4, false, &mut cores), None);
    assert_eq!(mock_attempt_steal(1, 5, 4, false, &mut cores), None);

    // Core 4 in view 5 steals from core 3 (same view 5!) even though core 2 is deeper!
    assert_eq!(mock_attempt_steal(4, 5, 4, false, &mut cores), Some((11, 5)));
    assert_eq!(cores[3].queue.len(), 1);

    // Now core 3 has depth 1 (< 2): MUST NOT steal core 3's last task; falls back to deepest core 2!
    assert_eq!(mock_attempt_steal(4, 5, 4, false, &mut cores), Some((4, 9)));
    assert_eq!(cores[3].queue.len(), 1, "victim's last task must preserve cache affinity");
    assert_eq!(cores[2].queue.len(), 3);
}

#[test]
fn an_idle_core_takes_a_last_task_that_waits_behind_a_ready_one() {
    let mut cores: Vec<MockCore> = (0..6)
        .map(|_| MockCore { queue: Vec::new(), steal_view: 0, runs_ready: false })
        .collect();
    cores[3].queue = vec![(10, 5)];
    assert_eq!(mock_attempt_steal(4, 5, 4, true, &mut cores), None, "core 3 is about to run it itself");
    cores[3].runs_ready = true;
    assert_eq!(mock_attempt_steal(4, 5, 4, false, &mut cores), None, "a core with work of its own leaves it");
    assert_eq!(mock_attempt_steal(4, 5, 4, true, &mut cores), Some((10, 5)));
}

/// Two threads that never sleep begin on core 2 while cores 3 to 5 are idle. Each tick every
/// core runs one task and puts it back at its home. Returns the ticks each of them ran.
fn two_busy_threads(idle_core_takes_the_last: bool) -> [usize; 2] {
    let mut home = [2usize; 2];
    let mut ran = [0; 2];
    let mut queue: [std::collections::VecDeque<usize>; 6] = Default::default();
    queue[2].extend([0, 1]);
    for _ in 0..1000 {
        let mut running = [None; 6];
        for core in 2..6 { running[core] = queue[core].pop_front(); }
        for core in 2..6 {
            if running[core].is_some() || !idle_core_takes_the_last { continue; }
            let Some(victim) = (2..6).find(|&v| running[v].is_some() && !queue[v].is_empty()) else { continue };
            running[core] = queue[victim].pop_front();
            home[running[core].unwrap()] = core;
        }
        for task in running.into_iter().flatten() { ran[task] += 1; queue[home[task]].push_back(task); }
    }
    ran
}

#[test]
fn two_busy_threads_of_one_program_part_for_good() {
    assert_eq!(two_busy_threads(false), [500, 500], "half a core each, beside three idle ones");
    assert_eq!(two_busy_threads(true), [1000, 1000]);
}

/// Which idle core takes the thread that waits on core 3, when each core looks in turn from
/// `first` on. Eight physical cores of two threads (`c` and `c + 8`), desktop on 0, and a
/// busy thread of the same program on 5, as in Doom on the x17.
fn who_takes_the_waiting_thread(whole_core_first: bool, first: usize) -> usize {
    let busy = |c: usize| [0, 3, 5].contains(&c);
    let twin = |c: usize| (c + 8) % 16;
    (0..14).map(|i| 2 + (first + i) % 14).filter(|&c| !busy(c))
        .find(|&c| !(whole_core_first && busy(twin(c)) && (2..16).any(|o| !busy(o) && !busy(twin(o)))))
        .unwrap()
}

#[test]
fn a_waiting_thread_goes_to_a_physical_core_that_is_idle_as_a_whole() {
    let shares = |rule| (0..14).filter(|&first| [8, 11, 13].contains(&who_takes_the_waiting_thread(rule, first))).count();
    assert_eq!(shares(false), 3, "three of fourteen starts end beside a busy thread");
    assert_eq!(shares(true), 0);
    let sched = std::fs::read_to_string("kernel/src/scheduler.rs").unwrap();
    assert!(sched.contains("else if self.twin_runs() && pair::whole_idle("), "the kernel follows this rule");
}

/// `scheduler_pair::beside` over the wakes of a helper thread on core 5: a game's thread keeps
/// the twin busy `busy` wakes of ten. Returns the wake at which the helper gets another core.
fn helper_parts_at(busy: u32, wakes: u32) -> Option<u32> {
    let mut count = 0u32;
    for n in 0..wakes {
        if n * 7 % 10 >= busy { count = count.saturating_sub(1); continue; }
        if count + 1 >= 32 { return Some(n + 1); }
        count += 1;
    }
    None
}

#[test]
fn a_thread_that_keeps_waking_beside_a_busy_one_gets_a_core_of_its_own() {
    // Doom's helper wakes about 580 times a second: parted within a tenth of a second.
    assert_eq!(helper_parts_at(10, 5800), Some(32));
    assert!(helper_parts_at(9, 5800).unwrap() < 58);
    // Beside a thread that runs less than half of the time nothing moves.
    assert_eq!(helper_parts_at(4, 58_000), None);
    let pair = std::fs::read_to_string("kernel/src/scheduler_pair.rs").unwrap();
    assert!(pair.contains("pub const PART_AT: u32 = 32;"));
    assert!(pair.contains("return (count.saturating_sub(1), false);"));
    assert!(pair.contains("if count + 1 >= PART_AT { (0, true) } else { (count + 1, false) }"));
    let sched = std::fs::read_to_string("kernel/src/scheduler.rs").unwrap();
    assert!(sched.contains("if woken { pair::home_for_wake("), "every wake asks");
}

/// `Scheduler::take_queued` for the two normal queues: a service that computes goes back to
/// `runqueue` at every tick. Returns the longest wait of the program beside it, in ticks.
fn longest_wait(take_turns: bool) -> usize {
    use std::collections::VecDeque;
    let (mut runqueue, mut stealable) = (VecDeque::from(["service"]), VecDeque::from(["program"]));
    let (mut program_turn, mut waited, mut worst) = (false, 0, 0);
    for _ in 0..2000 {
        let program_first = take_turns && program_turn;
        program_turn = !program_turn;
        let next = if program_first {
            stealable.pop_front().or_else(|| runqueue.pop_front())
        } else {
            runqueue.pop_front().or_else(|| stealable.pop_front())
        };
        match next {
            Some("program") => { waited = 0; stealable.push_back("program"); }
            Some(service) => { waited += 1; runqueue.push_back(service); }
            None => unreachable!(),
        }
        worst = worst.max(waited);
    }
    worst
}

#[test]
fn a_computing_service_and_a_program_take_turns() {
    assert_eq!(longest_wait(false), 2000, "in a fixed order the program never runs");
    assert_eq!(longest_wait(true), 1);
    let sched = std::fs::read_to_string("kernel/src/scheduler.rs").expect("read scheduler.rs");
    assert!(sched.contains("self.program_turn.fetch_xor(true, R)"), "take_queued must alternate between its normal queues");
}
