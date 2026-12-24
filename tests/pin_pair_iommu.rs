// SPDX-License-Identifier: GPL-3.0-only
//! Standalone host falsification test & micro-bench for persistent dual-domain
//! IOMMU `PinPair` slabs, DMA-after-exit `sink` redirection, 2 MiB superpage
//! eligibility, and PCIe ACS (`0x000D`) BAR1 P2P probing.
//!
//! Run:
//!   rustc --edition=2021 --test tests/pin_pair_iommu.rs -o /tmp/mw8-b/pin_pair_iommu && /tmp/mw8-b/pin_pair_iommu
//! Release micro-bench:
//!   rustc -O --edition=2021 --test tests/pin_pair_iommu.rs -o /tmp/mw8-b/pin_pair_iommu && /tmp/mw8-b/pin_pair_iommu -- --nocapture

#![allow(dead_code)]

extern crate alloc;

pub const PAGE: u64 = 4096;
const SUPERPAGE_BYTES: u64 = 2 * 1024 * 1024;
const SUPERPAGE_PAGES: usize = (SUPERPAGE_BYTES / PAGE) as usize;
const CHUNK_BYTES: u64 = 32 * 1024 * 1024;
const CHUNK_PAGES: usize = (CHUNK_BYTES / PAGE) as usize; // 8,192 pages per 32 MiB chunk
const STREAM_CHUNKS: usize = 16; // 16 * 32 MiB = 512 MiB
const WINDOW_BYTES: u64 = 128 * 1024 * 1024;
const WINDOW_WORDS: usize = (WINDOW_BYTES / PAGE / 64) as usize;
const MAX_LOANS: usize = 64;

const DEVICE_READ: u64 = 1;
const DEVICE_WRITE: u64 = 2;
const DENIED: u64 = u64::MAX;
const NO_IOMMU: u64 = u64::MAX - 1;
const EXHAUSTED: u64 = u64::MAX - 2;
const UNCERTAIN: u64 = u64::MAX - 3;

#[path = "../crates/sex-iommu/src/table.rs"]
mod table;
#[path = "../crates/sex-iommu/src/window.rs"]
mod window;
#[path = "../crates/sex-iommu/src/offer.rs"]
mod offer;
#[path = "../crates/sex-elope/src/acs.rs"]
mod acs;

use std::time::Instant;
use table::{Format, Frames, Table, READ, WRITE};
use window::Window;

/// Counting page-table backing store mirroring `kernel/src/iommu.rs`'s `KernelFrames`.
struct CountingFrames {
    pages: Vec<[u64; 512]>,
    pte_writes: u64,
}

impl CountingFrames {
    fn new() -> Self {
        Self { pages: Vec::new(), pte_writes: 0 }
    }
}

impl Frames for CountingFrames {
    fn alloc(&mut self) -> Option<u64> {
        let idx = self.pages.len() as u64;
        self.pages.push([0u64; 512]);
        Some(idx * PAGE)
    }

    fn read(&self, table: u64, index: usize) -> u64 {
        self.pages[(table / PAGE) as usize][index]
    }

    fn write(&mut self, table: u64, index: usize, value: u64) {
        self.pte_writes += 1;
        self.pages[(table / PAGE) as usize][index] = value;
    }
}

struct Loan {
    address: u64,
    pages: u64,
    lender: u32,
    client: u32,
    frames: Vec<u64>,
}

struct Domain {
    pd: u32,
    did: u16,
    table: Table,
    window: Window<WINDOW_WORDS>,
    loans: Vec<Loan>,
    active: bool,
    stuck: u64,
}

impl Domain {
    fn full(&self) -> bool {
        self.loans.len() >= MAX_LOANS
    }

    fn take(&mut self, pages: u64) -> Option<u64> {
        let bytes = pages.checked_mul(PAGE)?;
        self.window.take(pages).filter(|a| a.checked_add(bytes).is_some())
    }

    fn give(&mut self, address: u64, pages: u64) {
        self.window.give(address, pages);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PinPairHandle {
    id: u64,
    iova_a: u64,
    iova_b: u64,
    pages: u64,
}

struct PinPair {
    id: u64,
    owner: u32,
    pages: u64,
    ends: [(u32, u64); 2],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Metrics {
    state_locks: u64,
    pte_writes: u64,
    iotlb_flushes: u64,
    frame_clone_bytes: u64,
}

/// Host model mirroring `kernel/src/iommu.rs` (`State`, `offer`, `lend_client`,
/// `end_loan`, `pin_pair`, `unpin_pair`, `end_client`, `client_lent`, `sink`).
struct IommuHarness {
    frames: CountingFrames,
    domains: Vec<Domain>,
    offers: offer::Offers<64>,
    pin_pairs: Vec<PinPair>,
    next_pair_id: u64,
    sink: u64,
    flush_after_map: bool,
    fail_next_flush: bool,
    state_locks: u64,
    iotlb_flushes: u64,
    frame_clone_bytes: u64,
}

impl IommuHarness {
    fn new(format: Format, flush_after_map: bool) -> Self {
        let mut frames = CountingFrames::new();
        let sink = 0xDEAD_0000u64; // Dedicated BOOT sink physical frame
        let mut domains = Vec::new();
        for (idx, &pd) in [3u32, 9u32].iter().enumerate() {
            let table = Table::new(&mut frames, 4, format).expect("table");
            let base = 0x4000_0000u64 + (idx as u64) * 0x4000_0000;
            table.prepare(&mut frames, base, WINDOW_BYTES).expect("prepare");
            domains.push(Domain {
                pd,
                did: (idx + 1) as u16,
                table,
                window: Window::new(base),
                loans: Vec::new(),
                active: true,
                stuck: 0,
            });
        }
        // Reset setup PTE writes so metrics measure runtime operations only.
        frames.pte_writes = 0;
        Self {
            frames,
            domains,
            offers: offer::Offers::new(),
            pin_pairs: Vec::new(),
            next_pair_id: 1,
            sink,
            flush_after_map,
            fail_next_flush: false,
            state_locks: 0,
            iotlb_flushes: 0,
            frame_clone_bytes: 0,
        }
    }

    fn metrics(&self) -> Metrics {
        Metrics {
            state_locks: self.state_locks,
            pte_writes: self.frames.pte_writes,
            iotlb_flushes: self.iotlb_flushes,
            frame_clone_bytes: self.frame_clone_bytes,
        }
    }

    fn reset_metrics(&mut self) {
        self.state_locks = 0;
        self.frames.pte_writes = 0;
        self.iotlb_flushes = 0;
        self.frame_clone_bytes = 0;
    }

    fn access_rights(access: u64) -> Option<u8> {
        (access != 0 && access & !(DEVICE_READ | DEVICE_WRITE) == 0).then_some(access as u8)
    }

    fn flush_domain(&mut self, _did: u16, map_only: bool) -> bool {
        if map_only && !self.flush_after_map {
            return true;
        }
        self.iotlb_flushes += 1;
        if self.fail_next_flush {
            self.fail_next_flush = false;
            return false;
        }
        true
    }

    fn map_loan(
        &mut self,
        i: usize,
        address: u64,
        frames: &[u64],
        r: u8,
        lender: u32,
        client: u32,
        kept: Vec<u64>,
    ) -> bool {
        let pages = frames.len() as u64;
        for (n, &frame) in frames.iter().enumerate() {
            if self.domains[i]
                .table
                .map(&mut self.frames, address + n as u64 * PAGE, frame, r, false)
                .is_err()
            {
                for undo in 0..n as u64 {
                    self.domains[i].table.unmap(&mut self.frames, address + undo * PAGE);
                }
                self.domains[i].give(address, pages);
                return false;
            }
        }
        self.domains[i].loans.push(Loan { address, pages, lender, client, frames: kept });
        let did = self.domains[i].did;
        self.flush_domain(did, true);
        true
    }

    fn end_loan(&mut self, i: usize, address: u64) -> Option<Result<u64, u64>> {
        let at = self.domains[i].loans.iter().position(|l| l.address == address)?;
        let loan = self.domains[i].loans.swap_remove(at);
        for n in 0..loan.pages {
            self.domains[i].table.unmap(&mut self.frames, loan.address + n * PAGE);
        }
        let did = self.domains[i].did;
        if !self.flush_domain(did, false) {
            self.domains[i].stuck += loan.pages;
            return Some(Err(loan.pages));
        }
        self.domains[i].give(loan.address, loan.pages);
        Some(Ok(loan.pages))
    }

    /// Baseline per-chunk path: OP_OFFER -> OP_LEND_CLIENT -> OP_RETURN_CLIENT (3 locks/chunk).
    fn baseline_chunk(&mut self, lender: u32, client: u32, driver_pd: u32, va: u64, frames: &[u64]) {
        let bytes = frames.len() as u64 * PAGE;
        // Lock 1: OP_OFFER
        self.state_locks += 1;
        assert!(self.offers.put(
            offer::Offer { client, va, bytes, lender: 0, access: DEVICE_WRITE },
            WINDOW_BYTES,
            DEVICE_READ | DEVICE_WRITE,
        ));
        // Lock 2: OP_LEND_CLIENT (maps all 8,192 PTEs + clones 64 KiB Vec<u64>)
        self.state_locks += 1;
        let i = self.domains.iter().position(|d| d.pd == driver_pd && d.active).unwrap();
        let off = self.offers.find(client, 0, va, bytes, DEVICE_WRITE).unwrap();
        let address = self.domains[i].window.take(frames.len() as u64).unwrap();
        self.frame_clone_bytes += (frames.len() * std::mem::size_of::<u64>()) as u64;
        assert!(self.map_loan(i, address, frames, WRITE, lender, client, frames.to_vec()));
        self.offers.take(off, bytes);
        // Lock 3: OP_RETURN_CLIENT (unmaps all 8,192 PTEs + 1 IOTLB flush)
        self.state_locks += 1;
        assert_eq!(self.end_loan(i, address), Some(Ok(frames.len() as u64)));
    }

    /// Persistent dual-domain `pin_pair` (mirrors `kernel/src/iommu.rs::pin_pair`).
    fn pin_pair(
        &mut self,
        owner: u32,
        client: u32,
        ends: [(u32, u64); 2],
        frames: &[u64],
    ) -> Result<PinPairHandle, u64> {
        let ra = Self::access_rights(ends[0].1).ok_or(DENIED)?;
        let rb = Self::access_rights(ends[1].1).ok_or(DENIED)?;
        let pages = frames.len() as u64;
        if owner == 0
            || ends[0].0 == ends[1].0
            || pages.checked_mul(PAGE).is_none_or(|b| b == 0 || b > WINDOW_BYTES)
            || frames.iter().any(|&f| f % PAGE != 0 || f & !0x000f_ffff_ffff_f000 != 0)
        {
            return Err(DENIED);
        }
        let mut tracked = Vec::new();
        if client != 0 {
            tracked.try_reserve_exact(frames.len()).map_err(|_| EXHAUSTED)?;
            tracked.extend_from_slice(frames);
            self.frame_clone_bytes += (frames.len() * std::mem::size_of::<u64>()) as u64;
        }
        // Single STATE.lock() for the entire dual-domain pin!
        self.state_locks += 1;
        let ia = self.domains.iter().position(|d| d.pd == ends[0].0 && d.active).ok_or(NO_IOMMU)?;
        let ib = self.domains.iter().position(|d| d.pd == ends[1].0 && d.active).ok_or(NO_IOMMU)?;
        let id = self.next_pair_id;
        let next = id.checked_add(1).ok_or(EXHAUSTED)?;
        if self.pin_pairs.len() >= MAX_LOANS || self.domains[ia].full() || self.domains[ib].full() {
            return Err(EXHAUSTED);
        }
        let iova_a = self.domains[ia].take(pages).ok_or(EXHAUSTED)?;
        let Some(iova_b) = self.domains[ib].take(pages) else {
            self.domains[ia].give(iova_a, pages);
            return Err(EXHAUSTED);
        };
        if !self.map_loan(ia, iova_a, frames, ra, 0, client, tracked) {
            self.domains[ib].give(iova_b, pages);
            return Err(DENIED);
        }
        if !self.map_loan(ib, iova_b, frames, rb, 0, client, Vec::new()) {
            let _ = self.end_loan(ia, iova_a);
            return Err(DENIED);
        }
        self.pin_pairs.push(PinPair { id, owner, pages, ends: [(ends[0].0, iova_a), (ends[1].0, iova_b)] });
        self.next_pair_id = next;
        Ok(PinPairHandle { id, iova_a, iova_b, pages })
    }

    /// Mirrors `OP_RETURN` guard preventing half-unmapping a live `PinPair`.
    fn op_return(&mut self, caller_pd: u32, iova: u64) -> Result<u64, u64> {
        self.state_locks += 1;
        let i = self.domains.iter().position(|d| d.pd == caller_pd).ok_or(NO_IOMMU)?;
        if self.pin_pairs.iter().any(|p| p.ends.contains(&(caller_pd, iova))) {
            return Err(DENIED);
        }
        match self.end_loan(i, iova) {
            Some(Ok(p)) => Ok(p),
            Some(Err(_)) => Err(UNCERTAIN),
            None => Err(DENIED),
        }
    }

    /// Mirrors `kernel/src/iommu.rs::unpin_pair`.
    fn unpin_pair(&mut self, caller_pd: u32, handle_id: u64) -> Result<u64, u64> {
        self.state_locks += 1;
        let at = self
            .pin_pairs
            .iter()
            .position(|p| handle_id != 0 && p.id == handle_id && p.owner == caller_pd)
            .ok_or(DENIED)?;
        let p = self.pin_pairs.swap_remove(at);
        let mut uncertain = false;
        for (pd, addr) in p.ends {
            if let Some(i) = self.domains.iter().position(|d| d.pd == pd) {
                uncertain |= matches!(self.end_loan(i, addr), Some(Err(_)));
            }
        }
        if uncertain { Err(UNCERTAIN) } else { Ok(p.pages) }
    }

    /// Mirrors `kernel/src/iommu.rs::client_lent`.
    fn client_lent(&self, pd: u32, frame: u64) -> bool {
        self.domains
            .iter()
            .any(|d| d.loans.iter().any(|l| l.client == pd && l.frames.contains(&frame)))
    }

    /// Mirrors `kernel/src/iommu.rs::end_client`: redirects live client PTEs in
    /// BOTH domains of a `PinPair` to `self.sink` before frames are freed.
    fn end_client(&mut self, pd: u32) {
        self.state_locks += 1;
        self.offers.end(pd);
        if pd == 0 {
            return;
        }
        let sink = self.sink;
        for i in 0..self.domains.len() {
            while let Some(a) = self.domains[i].loans.iter().find(|l| l.lender == pd).map(|l| l.address) {
                let _ = self.end_loan(i, a);
            }
            let mut moved = false;
            for n in 0..self.domains[i].loans.len() {
                if self.domains[i].loans[n].client != pd {
                    continue;
                }
                let (addr, pages) = (self.domains[i].loans[n].address, self.domains[i].loans[n].pages);
                for k in 0..pages {
                    self.domains[i].table.unmap(&mut self.frames, addr + k * PAGE);
                    let _ = self.domains[i].table.map(&mut self.frames, addr + k * PAGE, sink, WRITE, false);
                }
                self.domains[i].loans[n].client = 0;
                self.domains[i].loans[n].frames.clear();
                moved = true;
            }
            let did = self.domains[i].did;
            if moved {
                self.flush_domain(did, false);
            }
        }
    }

    fn translate(&mut self, pd: u32, iova: u64) -> Option<(u64, u8)> {
        let i = self.domains.iter().position(|d| d.pd == pd)?;
        self.domains[i].table.translate(&mut self.frames, iova)
    }
}

/// Pure 2 MiB superpage planner matching `crates/sex-elope/src/pin_pair.rs`.
fn count_2m_superpage_ptes(iova: u64, frames: &[u64]) -> (usize, usize) {
    let (mut sp, mut p4k, mut idx) = (0usize, 0usize, 0usize);
    while idx < frames.len() {
        let cur_iova = iova + idx as u64 * PAGE;
        let base = frames[idx];
        let eligible = cur_iova % SUPERPAGE_BYTES == 0
            && base % SUPERPAGE_BYTES == 0
            && frames.len() - idx >= SUPERPAGE_PAGES
            && frames[idx..idx + SUPERPAGE_PAGES]
                .iter()
                .enumerate()
                .all(|(k, &f)| base.checked_add(k as u64 * PAGE) == Some(f));
        if eligible {
            sp += 1;
            idx += SUPERPAGE_PAGES;
        } else {
            p4k += 1;
            idx += 1;
        }
    }
    (sp, p4k)
}

fn contiguous_slab(base_pa: u64, pages: usize) -> Vec<u64> {
    (0..pages).map(|k| base_pa + k as u64 * PAGE).collect()
}

#[test]
fn bench_512_mib_baseline_vs_pin_pair() {
    let frames = contiguous_slab(0x1_0000_0000, CHUNK_PAGES); // 32 MiB, 2 MiB-aligned

    // 1. Baseline: 16 x 32 MiB (512 MiB) via OP_OFFER + OP_LEND_CLIENT + OP_RETURN_CLIENT per chunk.
    let mut base = IommuHarness::new(Format::Vtd, false);
    let t0 = Instant::now();
    for _ in 0..STREAM_CHUNKS {
        base.baseline_chunk(5, 42, 3, 0x2000_0000, &frames);
    }
    let base_ns = t0.elapsed().as_nanos();
    let bm = base.metrics();

    assert_eq!(bm.state_locks, (STREAM_CHUNKS as u64) * 3, "baseline: 3 STATE.lock() per chunk = 48");
    // 8,192 map PTE writes + 8,192 unmap PTE clears per chunk = 16,384 leaf writes/chunk.
    assert_eq!(bm.pte_writes, (STREAM_CHUNKS as u64) * (CHUNK_PAGES as u64) * 2);
    assert_eq!(bm.iotlb_flushes, STREAM_CHUNKS as u64, "baseline: 1 IOTLB flush per chunk = 16");
    assert_eq!(bm.frame_clone_bytes, (STREAM_CHUNKS as u64) * (CHUNK_PAGES as u64) * 8);

    // 2. PinPair: single pin_pair setup, then 16 x 32 MiB steady-state chunks with ZERO IOMMU ops!
    let mut pair = IommuHarness::new(Format::Vtd, false);
    let handle = pair
        .pin_pair(5, 42, [(3, DEVICE_WRITE), (9, DEVICE_READ)], &frames)
        .expect("pin_pair 32 MiB");
    let setup = pair.metrics();
    assert_eq!(setup.state_locks, 1, "PinPair setup takes exactly 1 STATE.lock()");
    assert_eq!(setup.pte_writes, (CHUNK_PAGES as u64) * 2, "1x map in domain A + 1x map in domain B");
    assert_eq!(setup.iotlb_flushes, 0, "VT-d non-caching mode needs 0 flushes on map");
    assert_eq!(setup.frame_clone_bytes, (CHUNK_PAGES as u64) * 8, "1x frame tracking Vec, never duplicated");

    // Steady-state streaming loop across 16 x 32 MiB = 512 MiB:
    pair.reset_metrics();
    let t1 = Instant::now();
    let mut streamed_bytes = 0u64;
    for chunk in 0..STREAM_CHUNKS {
        let drive_iova = handle.iova_a;
        let gpu_iova = handle.iova_b;
        // Spot-check first & last page translations remain live across every chunk.
        let last_off = (CHUNK_PAGES as u64 - 1) * PAGE;
        assert_eq!(pair.translate(3, drive_iova), Some((frames[0], WRITE)));
        assert_eq!(pair.translate(9, gpu_iova + last_off), Some((frames[CHUNK_PAGES - 1], READ)));
        streamed_bytes += CHUNK_BYTES;
        std::hint::black_box((chunk, drive_iova, gpu_iova));
    }
    let steady_ns = t1.elapsed().as_nanos();
    let sm = pair.metrics();

    assert_eq!(streamed_bytes, 512 * 1024 * 1024);
    assert_eq!(sm.state_locks, 0, "ZERO STATE.lock() per steady-state chunk");
    assert_eq!(sm.pte_writes, 0, "ZERO PTE rewrites per steady-state chunk");
    assert_eq!(sm.iotlb_flushes, 0, "ZERO IOTLB flushes per steady-state chunk");
    assert_eq!(sm.frame_clone_bytes, 0, "ZERO Vec clones per steady-state chunk");

    // Teardown cleanly unmaps both domains and frees both windows.
    assert_eq!(pair.unpin_pair(5, handle.id), Ok(CHUNK_PAGES as u64));
    assert_eq!(pair.domains[0].window.pages_used(), 0);
    assert_eq!(pair.domains[1].window.pages_used(), 0);

    let (sp_2m, p_4k) = count_2m_superpage_ptes(handle.iova_a, &frames);
    assert_eq!((sp_2m, p_4k), (16, 0), "32 MiB aligned contiguous slab = 16x 2 MiB superpages");

    eprintln!(
        "[bench.pin_pair 512 MiB] baseline: locks={} pte_writes={} flushes={} clone_kib={} time_us={:.1} | \
         pin_pair setup: locks={} pte_writes={} | steady-state (16x32MiB): locks={} pte_writes={} flushes={} time_us={:.1} | 2MiB_ptes={}/{}",
        bm.state_locks,
        bm.pte_writes,
        bm.iotlb_flushes,
        bm.frame_clone_bytes / 1024,
        base_ns as f64 / 1_000.0,
        setup.state_locks,
        setup.pte_writes,
        sm.state_locks,
        sm.pte_writes,
        sm.iotlb_flushes,
        steady_ns as f64 / 1_000.0,
        sp_2m,
        CHUNK_PAGES,
    );
}

#[test]
fn exit_mid_stream_redirects_both_domains_to_sink_and_prevents_uaf() {
    for format in [Format::Vtd, Format::AmdVi] {
        let mut h = IommuHarness::new(format, false);
        let frames = contiguous_slab(0x2_0000_0000, 16);
        let handle = h
            .pin_pair(5, 42, [(3, DEVICE_WRITE), (9, DEVICE_READ)], &frames)
            .expect("pin_pair");

        // While live, client frames are pinned and both domains translate to real frames.
        for &f in &frames {
            assert!(h.client_lent(42, f));
        }
        assert_eq!(h.translate(3, handle.iova_a), Some((frames[0], WRITE)));
        assert_eq!(h.translate(9, handle.iova_b), Some((frames[0], READ)));

        // Client 42 exits mid-stream while drive & GPU may still have DMA in flight!
        h.reset_metrics();
        h.end_client(42);

        // Both domains' IOTLBs were flushed and ALL pages now point at `h.sink` (WRITE-only).
        assert_eq!(h.iotlb_flushes, 2, "both domains must flush IOTLB after sink redirect");
        for k in 0..frames.len() as u64 {
            assert_eq!(h.translate(3, handle.iova_a + k * PAGE), Some((h.sink, WRITE)));
            assert_eq!(h.translate(9, handle.iova_b + k * PAGE), Some((h.sink, WRITE)));
            assert!(!h.client_lent(42, frames[k as usize]), "client frames safely released after sink redirect");
        }

        // Surviving owner later calls unpin_pair: cleanly unmaps sink PTEs & frees both windows.
        assert_eq!(h.unpin_pair(5, handle.id), Ok(16));
        assert_eq!(h.translate(3, handle.iova_a), None);
        assert_eq!(h.translate(9, handle.iova_b), None);
        assert_eq!(h.domains[0].window.pages_used(), 0);
        assert_eq!(h.domains[1].window.pages_used(), 0);
    }
}

#[test]
fn double_unpin_and_cross_domain_unauthorized_unpin_rejected() {
    let mut h = IommuHarness::new(Format::Vtd, false);
    let frames = contiguous_slab(0x3_0000_0000, 8);
    let h1 = h.pin_pair(5, 42, [(3, DEVICE_WRITE), (9, DEVICE_READ)], &frames).unwrap();
    assert_eq!(h1.id, 1);

    // Cross-domain unauthorized callers (unrelated domain 99, peer A = 3, peer B = 9, pd 0) MUST fail.
    for bad_caller in [0u32, 3, 9, 42, 99] {
        assert_eq!(h.unpin_pair(bad_caller, h1.id), Err(DENIED), "caller {bad_caller} must be denied");
    }
    // Single-domain OP_RETURN must NOT half-unmap a live PinPair.
    assert_eq!(h.op_return(3, h1.iova_a), Err(DENIED));
    assert_eq!(h.op_return(9, h1.iova_b), Err(DENIED));
    // Both domains remain mapped and intact after rejected unpins.
    assert_eq!(h.translate(3, h1.iova_a), Some((frames[0], WRITE)));
    assert_eq!(h.translate(9, h1.iova_b), Some((frames[0], READ)));

    // Authorized owner unpins cleanly once; second unpin is rejected!
    assert_eq!(h.unpin_pair(5, h1.id), Ok(8));
    assert_eq!(h.unpin_pair(5, h1.id), Err(DENIED), "double-unpin must be rejected");
    assert_eq!(h.unpin_pair(5, 0), Err(DENIED), "handle 0 must be rejected");

    // Monotonic generation handle never recycles old IDs.
    let h2 = h.pin_pair(5, 42, [(3, DEVICE_WRITE), (9, DEVICE_READ)], &frames).unwrap();
    assert_eq!(h2.id, 2);
    assert_eq!(h.unpin_pair(5, h1.id), Err(DENIED), "stale generation handle must stay rejected");
    assert_eq!(h.unpin_pair(5, h2.id), Ok(8));
}

#[test]
fn bounds_alignment_overflow_and_flush_timeout_safety() {
    let mut h = IommuHarness::new(Format::Vtd, false);
    let good = contiguous_slab(0x4_0000_0000, 4);

    // Same domain A == B rejected.
    assert_eq!(h.pin_pair(5, 42, [(3, DEVICE_WRITE), (3, DEVICE_READ)], &good), Err(DENIED));
    // Owner 0 or empty frames rejected.
    assert_eq!(h.pin_pair(0, 42, [(3, DEVICE_WRITE), (9, DEVICE_READ)], &good), Err(DENIED));
    assert_eq!(h.pin_pair(5, 42, [(3, DEVICE_WRITE), (9, DEVICE_READ)], &[]), Err(DENIED));
    // Bad access flags rejected.
    assert_eq!(h.pin_pair(5, 42, [(3, 0), (9, DEVICE_READ)], &good), Err(DENIED));
    assert_eq!(h.pin_pair(5, 42, [(3, 4), (9, DEVICE_READ)], &good), Err(DENIED));
    // Unaligned physical frame and >52-bit physical frame rejected.
    assert_eq!(h.pin_pair(5, 42, [(3, DEVICE_WRITE), (9, DEVICE_READ)], &[0x1001]), Err(DENIED));
    assert_eq!(h.pin_pair(5, 42, [(3, DEVICE_WRITE), (9, DEVICE_READ)], &[1u64 << 52]), Err(DENIED));
    // Inactive / unknown domain rejected with NO_IOMMU.
    assert_eq!(h.pin_pair(5, 42, [(3, DEVICE_WRITE), (77, DEVICE_READ)], &good), Err(NO_IOMMU));
    // Generation counter overflow rejected cleanly.
    h.next_pair_id = u64::MAX;
    assert_eq!(h.pin_pair(5, 42, [(3, DEVICE_WRITE), (9, DEVICE_READ)], &good), Err(EXHAUSTED));
    h.next_pair_id = 1;

    // IOTLB flush timeout on domain A still unmaps & flushes domain B and returns UNCERTAIN.
    let pair = h.pin_pair(5, 42, [(3, DEVICE_WRITE), (9, DEVICE_READ)], &good).unwrap();
    h.fail_next_flush = true;
    assert_eq!(h.unpin_pair(5, pair.id), Err(UNCERTAIN));
    assert_eq!(h.domains[0].stuck, 4, "domain A timed-out pages kept stuck");
    assert_eq!(h.domains[1].stuck, 0, "domain B still unmapped & flushed cleanly");
    assert_eq!(h.domains[1].window.pages_used(), 0, "domain B window freed even when domain A timed out");
}

#[test]
fn superpage_2m_eligibility_and_acs_probe_verified() {
    // 2 MiB superpage eligibility on 32 MiB slab vs fragmented slab.
    let aligned = contiguous_slab(0x1_0000_0000, CHUNK_PAGES);
    assert_eq!(count_2m_superpage_ptes(0x4000_0000, &aligned), (16, 0));

    let mut fragmented = contiguous_slab(0x1_0000_0000, SUPERPAGE_PAGES * 2);
    fragmented[3] += 0x20_0000;
    assert_eq!(count_2m_superpage_ptes(0x4000_0000, &fragmented), (1, SUPERPAGE_PAGES));

    // Real PCIe ACS Extended Cap (0x000D) probe from crates/sex-elope/src/acs.rs.
    let mut p2p_clean = vec![0u8; acs::PCIE_CFG_SPACE_LEN];
    let hdr = (acs::PCIE_EXT_CAP_ID_ACS as u32) | (1u32 << 16);
    p2p_clean[0x100..0x104].copy_from_slice(&hdr.to_le_bytes());
    let cap = acs::AcsBits::SV | acs::AcsBits::RR | acs::AcsBits::CR | acs::AcsBits::UF | acs::AcsBits::DT;
    p2p_clean[0x104..0x106].copy_from_slice(&cap.to_le_bytes());
    p2p_clean[0x106..0x108].copy_from_slice(&(acs::AcsBits::SV | acs::AcsBits::DT).to_le_bytes());

    assert_eq!(
        acs::classify_root_port_pair(&p2p_clean, &p2p_clean, true),
        acs::P2pVerdict::DirectBar1Safe
    );
    assert_eq!(
        acs::classify_root_port_pair(&p2p_clean, &p2p_clean, false),
        acs::P2pVerdict::FallbackToDualPin(acs::FallbackReason::UnverifiedHostBridge)
    );

    // Enable RR bit -> must fall back to dual-pin.
    let mut p2p_redir = p2p_clean.clone();
    p2p_redir[0x106..0x108].copy_from_slice(&(acs::AcsBits::SV | acs::AcsBits::RR).to_le_bytes());
    assert_eq!(
        acs::classify_root_port_pair(&p2p_clean, &p2p_redir, true),
        acs::P2pVerdict::FallbackToDualPin(acs::FallbackReason::AcsRequestRedirect)
    );
}
