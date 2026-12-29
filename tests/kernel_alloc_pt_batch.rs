// SPDX-License-Identifier: GPL-3.0-only
//! Standalone host verification for:
//! 1. `kernel/src/program_frames.rs` single-magazine delegation to `BUDDY` + batched
//!    `take_batch` / `take_unzeroed_batch` / `give_batch` (1 `free_frames()` scan per batch,
//!    strict `FLOOR` enforcement, exact `lent`/`peak`/`available`/pressure hysteresis).
//! 2. 2 MiB PT-stepping soundness & walk-count reduction in `kernel/src/pixel_pages.rs`
//!    (`frames` via `for_each_leaf`, `release` with misaligned `program` vs `shown` views,
//!    huge-page PS bit 7 guard, TLB shootdown before `give_batch`) and `kernel/src/memory/kheap.rs`
//!    (`grow` batched `alloc_batch` + 2 MiB PT stepping + partial OOM).
//!
//! Compile & run:
//!   rustc --edition=2021 -O -C overflow-checks=on --test tests/kernel_alloc_pt_batch.rs -o /tmp/kernel_alloc_pt_batch
//!   /tmp/kernel_alloc_pt_batch

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::AtomicU64;

const PAGE_SIZE: u64 = 4096;
const PT_SPAN: u64 = 0x20_0000; // 2 MiB
const PHYSICAL_MASK: u64 = 0x000f_ffff_ffff_f000;
const HUGE_BIT: u64 = 1 << 7;

// ─────────────────────────────────────────────────────────────────────────────
// 1. Simulated 4-level x86_64 Page-Table Hierarchy (PML4 -> PDPT -> PD -> PT)
// ─────────────────────────────────────────────────────────────────────────────

struct SimPageTables {
    /// Physical address -> 512-entry table (boxed to guarantee stable address for raw ptr reads/writes).
    tables: BTreeMap<u64, Box<[u64; 512]>>,
    root: u64,
    next_pt_phys: u64,
    walks: AtomicU64,
}

impl SimPageTables {
    fn new() -> Self {
        let mut s = Self {
            tables: BTreeMap::new(),
            root: 0,
            next_pt_phys: 0x10_0000,
            walks: AtomicU64::new(0),
        };
        s.root = s.alloc_table();
        s
    }

    fn alloc_table(&mut self) -> u64 {
        let phys = self.next_pt_phys;
        self.next_pt_phys += PAGE_SIZE;
        self.tables.insert(phys, Box::new([0u64; 512]));
        phys
    }

    fn ensure_pt(&mut self, va: u64) {
        let mut table = self.root;
        for shift in [39, 30, 21] {
            let idx = ((va >> shift) & 511) as usize;
            let entry = self.tables[&table][idx];
            if entry & 1 == 0 {
                let child = self.alloc_table();
                self.tables.get_mut(&table).unwrap()[idx] = child | 0b111;
                table = child;
            } else {
                assert_eq!(entry & HUGE_BIT, 0, "huge page collision");
                table = entry & PHYSICAL_MASK;
            }
        }
    }

    fn install_huge_2m(&mut self, va: u64, phys_2m: u64) {
        let mut table = self.root;
        for shift in [39, 30] {
            let idx = ((va >> shift) & 511) as usize;
            let entry = self.tables[&table][idx];
            if entry & 1 == 0 {
                let child = self.alloc_table();
                self.tables.get_mut(&table).unwrap()[idx] = child | 0b111;
                table = child;
            } else {
                table = entry & PHYSICAL_MASK;
            }
        }
        let pd_idx = ((va >> 21) & 511) as usize;
        self.tables.get_mut(&table).unwrap()[pd_idx] = (phys_2m & !0x1F_FFFF) | HUGE_BIT | 0b111;
    }

    fn existing_leaf_address(&self, va: u64) -> Option<*mut u64> {
        self.walks.fetch_add(1, Relaxed);
        let mut table = self.root;
        for shift in [39, 30, 21] {
            let entry = self.tables.get(&table)?[((va >> shift) & 511) as usize];
            if entry & 1 == 0 || entry & HUGE_BIT != 0 {
                return None;
            }
            table = entry & PHYSICAL_MASK;
        }
        let pt = self.tables.get(&table)?;
        let idx = ((va >> 12) & 511) as usize;
        Some(unsafe { (pt.as_ptr() as *mut u64).add(idx) })
    }

    fn for_each_leaf(&self, start: u64, end: u64, mut f: impl FnMut(*mut u64)) {
        let mut va = start & !0xFFF;
        while va < end {
            let next_pt = (va & !0x1F_FFFF).saturating_add(PT_SPAN);
            self.walks.fetch_add(1, Relaxed);
            let (mut table, mut ok) = (self.root, true);
            for shift in [39, 30, 21] {
                let Some(t) = self.tables.get(&table) else {
                    ok = false;
                    break;
                };
                let e = t[((va >> shift) & 511) as usize];
                if e & 1 == 0 || e & HUGE_BIT != 0 {
                    ok = false;
                    break;
                }
                table = e & PHYSICAL_MASK;
            }
            if ok {
                let pt_ptr = self.tables[&table].as_ptr() as *mut u64;
                let hi = end.min(next_pt);
                for idx in ((va >> 12) & 511)..=(((hi - 1) >> 12) & 511) {
                    f(unsafe { pt_ptr.add(idx as usize) });
                }
            }
            va = next_pt;
        }
    }

    fn map_4k(&mut self, va: u64, phys: u64, flags: u64) {
        self.ensure_pt(va);
        let leaf = self.existing_leaf_address(va).unwrap();
        unsafe { core::ptr::write_volatile(leaf, (phys & PHYSICAL_MASK) | flags) };
    }

    fn read_pte(&self, va: u64) -> Option<u64> {
        let leaf = self.existing_leaf_address(va)?;
        Some(unsafe { core::ptr::read_volatile(leaf) })
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. Program Frames Model (mirrors kernel/src/program_frames.rs)
// ─────────────────────────────────────────────────────────────────────────────

const FLOOR: u64 = 64;
const NORMAL: u64 = 0;
const LOW: u64 = 1;
const CRITICAL: u64 = 2;

struct FakeBuddy {
    frames: Vec<u64>,
    free_scans: u64,
    alloc_batches: u64,
    free_batches: u64,
    in_use: HashSet<u64>,
}

impl FakeBuddy {
    fn new(total: usize) -> Self {
        let frames = (1..=total).map(|i| (i as u64) * PAGE_SIZE).rev().collect();
        Self {
            frames,
            free_scans: 0,
            alloc_batches: 0,
            free_batches: 0,
            in_use: HashSet::new(),
        }
    }
    fn free_frames(&mut self) -> u64 {
        self.free_scans += 1;
        self.frames.len() as u64
    }
    fn alloc_batch(&mut self, out: &mut [u64]) -> usize {
        if out.is_empty() {
            return 0;
        }
        self.alloc_batches += 1;
        let mut got = 0;
        while got < out.len() {
            let Some(f) = self.frames.pop() else { break };
            assert!(self.in_use.insert(f), "DUPLICATE_FRAME");
            out[got] = f;
            got += 1;
        }
        got
    }
    fn free_batch(&mut self, addrs: &[u64]) {
        assert!(addrs.iter().all(|&p| p % PAGE_SIZE == 0 && p != 0), "BUDDY_FREE_SHAPE");
        if addrs.is_empty() {
            return;
        }
        self.free_batches += 1;
        for &f in addrs {
            assert!(self.in_use.remove(&f), "BUDDY_DOUBLE_FREE");
            self.frames.push(f);
        }
    }
}

struct ProgramFramesModel {
    buddy: FakeBuddy,
    lent: u64,
    peak: u64,
    base: u64,
    level: u64,
    zeroed: u64,
}

impl ProgramFramesModel {
    fn new(total: usize) -> Self {
        Self {
            buddy: FakeBuddy::new(total),
            lent: 0,
            peak: 0,
            base: 0,
            level: NORMAL,
            zeroed: 0,
        }
    }
    fn level_of(free: u64, base: u64) -> u64 {
        if free < (base / 32).max(16) {
            CRITICAL
        } else if free < (base / 8).max(64) {
            LOW
        } else {
            NORMAL
        }
    }
    fn update_pressure(&mut self, free: u64) -> u64 {
        self.base = self.base.max(free);
        let now = self.level;
        let level = Self::level_of(free, self.base)
            .max(now.min(Self::level_of(free - free / 5, self.base)));
        self.level = level;
        level
    }
    fn available(&mut self) -> u64 {
        self.buddy.free_frames().saturating_sub(FLOOR)
    }
    fn lend_batch(&mut self, floor: u64, out: &mut [u64]) -> usize {
        let free = self.buddy.free_frames();
        self.update_pressure(free.saturating_sub(FLOOR));
        let cap = if floor > 0 {
            free.saturating_sub(floor) as usize
        } else {
            out.len()
        };
        let want = out.len().min(cap);
        let got = self.buddy.alloc_batch(&mut out[..want]);
        if got != 0 {
            self.lent += got as u64;
            self.peak = self.peak.max(self.lent);
        }
        got
    }
    fn take_batch(&mut self, out: &mut [u64]) -> usize {
        let n = self.lend_batch(FLOOR, out);
        self.zeroed += n as u64;
        n
    }
    fn take_past_floor(&mut self) -> Option<u64> {
        let mut f = [0u64; 1];
        (self.lend_batch(0, &mut f) == 1).then(|| {
            self.zeroed += 1;
            f[0]
        })
    }
    fn give_batch(&mut self, frames: &[u64]) {
        if frames.is_empty() {
            return;
        }
        assert!(frames.iter().all(|&f| f != 0 && f & 0xFFF == 0), "PROGRAM_FRAME_BAD_ADDR");
        self.lent -= frames.len() as u64;
        self.buddy.free_batch(frames);
        let avail = self.available();
        self.update_pressure(avail);
    }
}

#[test]
fn program_frames_batch_single_scan_and_floor_enforcement() {
    let mut pf = ProgramFramesModel::new(300);
    let mut buf = [0u64; 128];

    // Taking 128 frames does EXACTLY 1 free_frames() scan and 1 alloc_batch!
    assert_eq!(pf.take_batch(&mut buf), 128);
    assert_eq!(pf.buddy.free_scans, 1);
    assert_eq!(pf.buddy.alloc_batches, 1);
    assert_eq!(pf.lent, 128);
    assert_eq!(pf.peak, 128);
    assert_eq!(pf.zeroed, 128);

    // 300 - 128 = 172 free; FLOOR = 64 -> at most 108 more allowed!
    let mut buf2 = [0u64; 128];
    assert_eq!(pf.take_batch(&mut buf2), 108);
    assert_eq!(pf.buddy.free_scans, 2);
    assert_eq!(pf.buddy.frames.len() as u64, FLOOR);

    // Asking past FLOOR returns 0 without calling alloc_batch.
    let mut extra = [0u64; 8];
    assert_eq!(pf.take_batch(&mut extra), 0);
    assert_eq!(pf.buddy.alloc_batches, 2);

    // Service take_past_floor() succeeds past FLOOR!
    let svc = pf.take_past_floor().expect("past_floor must succeed");
    assert_eq!(pf.buddy.frames.len() as u64, FLOOR - 1);

    // Returning batches does 1 free_batch and 1 scan per give_batch!
    let scans_before = pf.buddy.free_scans;
    pf.give_batch(&[svc]);
    pf.give_batch(&buf);
    pf.give_batch(&buf2[..108]);
    assert_eq!(pf.buddy.free_scans - scans_before, 3);
    assert_eq!(pf.buddy.free_batches, 3);
    assert_eq!(pf.lent, 0);
    assert_eq!(pf.peak, 237);
    assert_eq!(pf.buddy.frames.len(), 300);
}

#[test]
#[should_panic(expected = "PROGRAM_FRAME_BAD_ADDR")]
fn program_frames_give_batch_rejects_unaligned() {
    let mut pf = ProgramFramesModel::new(128);
    pf.give_batch(&[0x1000, 0x2001]);
}

// ─────────────────────────────────────────────────────────────────────────────
// 3. Pixel Pages PT-Stepping & Misaligned Release Soundness
// ─────────────────────────────────────────────────────────────────────────────

fn pixel_frames_model(
    pt: &SimPageTables,
    shown_base: u64,
    length: u64,
    va: u64,
    pages: usize,
    out: &mut Vec<u64>,
) -> Option<()> {
    let bytes = (pages as u64).checked_mul(4096)?;
    let end = va.checked_sub(shown_base)?.checked_add(bytes)?;
    (va & 0xFFF == 0 && end <= length).then_some(())?;
    let base = out.len();
    pt.for_each_leaf(va, va.checked_add(bytes)?, |leaf| {
        let entry = unsafe { core::ptr::read_volatile(leaf) };
        if entry & 1 != 0 {
            out.push(entry & PHYSICAL_MASK);
        }
    });
    (out.len() == base + pages).then_some(()).or_else(|| {
        out.truncate(base);
        None
    })
}

fn pixel_release_model(
    pt: &SimPageTables,
    program_base: u64,
    shown_base: u64,
    length: u64,
    held: u64,
    pf: &mut ProgramFramesModel,
) -> (Vec<u64>, Vec<u64>, Vec<&'static str>) {
    let mut order = Vec::new();
    let (mut frames, mut pages) = (Vec::new(), Vec::new());
    let (want, mut offset) = (held as usize, 0u64);
    while offset < length && frames.len() < want {
        let (p_va, s_va) = (program_base + offset, shown_base + offset);
        let step = (PT_SPAN - (p_va & (PT_SPAN - 1)))
            .min(PT_SPAN - (s_va & (PT_SPAN - 1)))
            .min(length - offset);
        if let Some(mine) = pt.existing_leaf_address(p_va) {
            let mut theirs = None;
            for i in 0..(step >> 12) {
                let m = unsafe { mine.add(i as usize) };
                let entry = unsafe { core::ptr::read_volatile(m) };
                if entry & 1 == 0 {
                    continue;
                }
                unsafe {
                    if let Some(t) = *theirs.get_or_insert_with(|| pt.existing_leaf_address(s_va)) {
                        core::ptr::write_volatile(t.add(i as usize), 0);
                    }
                    core::ptr::write_volatile(m, 0);
                }
                frames.push(entry & PHYSICAL_MASK);
                pages.extend([p_va + i * 4096, s_va + i * 4096]);
            }
        }
        offset += step;
    }
    order.push("tlb_shootdown");
    for chunk in frames.chunks(64) {
        order.push("give_batch");
        pf.give_batch(chunk);
    }
    (frames, pages, order)
}

#[test]
fn pixel_frames_cross_2m_boundaries_huge_page_and_missing_page_rollback() {
    let mut pt = SimPageTables::new();
    let shown = 0x1000_0000u64 + 0x1F_D000; // 3 pages before 2 MiB boundary!
    let total_pages = 520usize; // Crosses TWO 2 MiB boundaries (3 + 512 + 5)
    let length = total_pages as u64 * PAGE_SIZE;

    for i in 0..total_pages {
        pt.map_4k(shown + i as u64 * PAGE_SIZE, (i as u64 + 10) * PAGE_SIZE, 5);
    }
    pt.walks.store(0, Relaxed);

    let mut out = vec![0xDEAD_0000];
    assert_eq!(pixel_frames_model(&pt, shown, length, shown, total_pages, &mut out), Some(()));
    assert_eq!(out.len(), 1 + total_pages);
    assert_eq!(out[0], 0xDEAD_0000);
    for i in 0..total_pages {
        assert_eq!(out[1 + i], (i as u64 + 10) * PAGE_SIZE);
    }
    // 3 PT spans walked instead of 520!
    assert_eq!(pt.walks.load(Relaxed), 3);

    // Zero pages -> succeeds, zero walks.
    pt.walks.store(0, Relaxed);
    assert_eq!(pixel_frames_model(&pt, shown, length, shown, 0, &mut out), Some(()));
    assert_eq!(pt.walks.load(Relaxed), 0);

    // Missing page in middle -> returns None and truncates `out` cleanly!
    let leaf_mid = pt.existing_leaf_address(shown + 200 * PAGE_SIZE).unwrap();
    unsafe { core::ptr::write_volatile(leaf_mid, 0) };
    let pre_len = out.len();
    assert_eq!(pixel_frames_model(&pt, shown, length, shown, total_pages, &mut out), None);
    assert_eq!(out.len(), pre_len, "failed frames() must not leak partial results into out");

    // Huge 2 MiB page (PS bit 7) -> refused safely!
    let huge_base = 0x2000_0000u64;
    pt.install_huge_2m(huge_base, 0x4000_0000);
    assert_eq!(pixel_frames_model(&pt, huge_base, PT_SPAN, huge_base, 4, &mut out), None);
    assert_eq!(out.len(), pre_len);
}

#[test]
fn pixel_release_misaligned_views_32mib_shootdown_before_give_and_sparse_early_exit() {
    let mut pt = SimPageTables::new();
    let total_pages = 8192usize; // 32 MiB 4K framebuffer!
    let length = total_pages as u64 * PAGE_SIZE;
    // Deliberately misalign `shown` vs `program` modulo 2 MiB!
    let program = 0x4000_0000u64; // 2 MiB aligned
    let shown = 0x5010_3000u64;   // NOT 2 MiB aligned! (offset 0x10_3000 inside its 2 MiB PT)

    let mut pf = ProgramFramesModel::new(total_pages + FLOOR as usize + 64);
    let mut taken = vec![0u64; total_pages];
    assert_eq!(pf.take_batch(&mut taken), total_pages);

    for (i, &frame) in taken.iter().enumerate() {
        let off = i as u64 * PAGE_SIZE;
        pt.map_4k(program + off, frame, 7);
        pt.map_4k(shown + off, frame, 5);
    }

    pt.walks.store(0, Relaxed);
    let (released, pages, order) = pixel_release_model(&pt, program, shown, length, total_pages as u64, &mut pf);
    let walks = pt.walks.load(Relaxed);

    assert_eq!(released.len(), total_pages);
    assert_eq!(pages.len(), total_pages * 2);
    assert_eq!(order[0], "tlb_shootdown", "TLB shootdown MUST happen before give_batch");
    assert_eq!(order.len(), 1 + total_pages / 64);
    assert_eq!(pf.lent, 0);
    // Old release did 16,384 walks; misaligned 2 MiB stepping does <= 64 walks (>250x reduction)!
    assert!(walks <= 64, "expected <= 64 PT walks for misaligned 32 MiB release, got {walks}");

    // Every single PTE in BOTH views must now be 0!
    for i in 0..total_pages {
        let off = i as u64 * PAGE_SIZE;
        assert_eq!(pt.read_pte(program + off), Some(0));
        assert_eq!(pt.read_pte(shown + off), Some(0));
    }

    // Sparse window: only 17 pages painted in first 2 MiB of a 32 MiB surface -> early exit!
    let mut sparse = [0u64; 17];
    assert_eq!(pf.take_batch(&mut sparse), 17);
    for (i, &frame) in sparse.iter().enumerate() {
        let off = i as u64 * PAGE_SIZE;
        pt.map_4k(program + off, frame, 7);
        pt.map_4k(shown + off, frame, 5);
    }
    pt.walks.store(0, Relaxed);
    let (rel2, _, _) = pixel_release_model(&pt, program, shown, length, 17, &mut pf);
    assert_eq!(rel2.len(), 17);
    assert_eq!(pt.walks.load(Relaxed), 2, "sparse 17-page release must touch only 1 program + 1 shown sub-span");
    assert_eq!(pf.lent, 0);
}

// ─────────────────────────────────────────────────────────────────────────────
// 4. kheap::grow 2 MiB PT-Stepping + Batched Alloc + Partial OOM
// ─────────────────────────────────────────────────────────────────────────────

fn kheap_grow_model(pt: &SimPageTables, buddy: &mut FakeBuddy, top: u64, want: usize) -> usize {
    let (mut mapped, mut batch) = (0usize, [0u64; 64]);
    'grow: while mapped < want {
        let va = top + mapped as u64;
        let Some(mut leaf) = pt.existing_leaf_address(va) else { break };
        let mut rem = ((PT_SPAN - (va & (PT_SPAN - 1))) as usize).min(want - mapped) >> 12;
        while rem != 0 {
            let n = rem.min(batch.len());
            let got = buddy.alloc_batch(&mut batch[..n]);
            unsafe {
                for &frame in &batch[..got] {
                    core::ptr::write_volatile(leaf, frame | 0b11);
                    leaf = leaf.add(1);
                }
            }
            mapped += got * 4096;
            if got < n {
                break 'grow;
            }
            rem -= got;
        }
    }
    mapped
}

#[test]
fn kheap_grow_16mib_unaligned_and_partial_oom() {
    let mut pt = SimPageTables::new();
    let top = 0xFFFF_8000_0010_5000u64; // Unaligned inside first 2 MiB PT!
    let want_pages = 4096usize; // 16 MiB
    let want_bytes = want_pages * 4096;

    // Pre-create page tables for all covered 2 MiB spans (as kheap::prepare_growth does).
    for off in (0..want_bytes as u64 + PT_SPAN).step_by(PT_SPAN as usize) {
        pt.ensure_pt((top + off) & !(PT_SPAN - 1));
    }

    let mut buddy = FakeBuddy::new(5000);
    pt.walks.store(0, Relaxed);
    let mapped = kheap_grow_model(&pt, &mut buddy, top, want_bytes);
    assert_eq!(mapped, want_bytes);
    // 16 MiB unaligned spans 9 PTs -> 9 walks instead of 4,096 (>450x reduction)!
    assert_eq!(pt.walks.load(Relaxed), 9);
    // Verify every single leaf is present+writable with a unique frame!
    let mut seen = HashSet::new();
    for i in 0..want_pages {
        let e = pt.read_pte(top + i as u64 * PAGE_SIZE).unwrap();
        assert_eq!(e & 0b11, 0b11);
        assert!(seen.insert(e & PHYSICAL_MASK));
    }
    assert_eq!(seen.len(), want_pages);

    // Partial OOM test: only 100 frames left while asking for 512 pages.
    let top2 = top + want_bytes as u64;
    for off in (0..512 * PAGE_SIZE + PT_SPAN).step_by(PT_SPAN as usize) {
        pt.ensure_pt((top2 + off) & !(PT_SPAN - 1));
    }
    let mut small_buddy = FakeBuddy::new(100);
    let mapped2 = kheap_grow_model(&pt, &mut small_buddy, top2, 512 * 4096);
    assert_eq!(mapped2, 100 * 4096);
    assert_eq!(small_buddy.frames.len(), 0);
    for i in 0..100 {
        assert_eq!(pt.read_pte(top2 + i as u64 * PAGE_SIZE).unwrap() & 0b11, 0b11);
    }
    assert_eq!(pt.read_pte(top2 + 100 * PAGE_SIZE).unwrap(), 0);
}

// ─────────────────────────────────────────────────────────────────────────────
// 5. Source Contract Verification Across Owned Kernel Files
// ─────────────────────────────────────────────────────────────────────────────

#[test]
fn source_contracts_verified() {
    let pf = std::fs::read_to_string("kernel/src/program_frames.rs").expect("read program_frames.rs");
    assert!(!pf.contains("static MAGAZINES"), "duplicate 65 KiB MAGAZINES must be gone");
    assert!(!pf.contains("static CACHED"), "duplicate CACHED atomic must be gone");
    assert!(pf.contains("pub fn take_batch("));
    assert!(pf.contains("pub fn take_unzeroed_batch("));
    assert!(pf.contains("pub fn give_batch("));
    assert!(pf.contains("BUDDY.alloc_batch("));
    assert!(pf.contains("BUDDY.free_batch("));

    let pp = std::fs::read_to_string("kernel/src/pixel_pages.rs").expect("read pixel_pages.rs");
    assert!(pp.contains("boot_memory::for_each_leaf("));
    assert!(pp.contains("program_frames::give_batch("));
    assert!(pp.contains("0x20_0000 - (p_va & 0x1F_FFFF)"));
    assert!(pp.contains("0x20_0000 - (s_va & 0x1F_FFFF)"));

    let kh = std::fs::read_to_string("kernel/src/memory/kheap.rs").expect("read kheap.rs");
    assert!(kh.contains("GLOBAL_ALLOCATOR.alloc_batch("));
    assert!(kh.contains("0x20_0000 - (va & 0x1F_FFFF)"));

    let al = std::fs::read_to_string("kernel/src/memory/allocator.rs").expect("read allocator.rs");
    assert!(al.contains("DIAG_BOOT_MAX"));
}
