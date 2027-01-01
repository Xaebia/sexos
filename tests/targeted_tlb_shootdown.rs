// SPDX-License-Identifier: GPL-3.0-only
//! Standalone host verification for W6-S2 (Targeted TLB Shootdowns via
//! `VIEW_ACTIVE_CORES`, APIC-ID-safe xAPIC unicast IPIs, `INVPCID_SINGLE_CONTEXT`,
//! and `>= 256` bounds guards + `HIGH_LAPIC` broadcast fallback).
//!
//! Compile & run:
//!   rustc --edition=2021 --test -D warnings tests/targeted_tlb_shootdown.rs -o /tmp/targeted_tlb_shootdown
//!   /tmp/targeted_tlb_shootdown

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const VECTOR: u8 = 0xF0;
const EVERYTHING: u64 = u64::MAX;
const COUNT: usize = 64;
const INVPCID_SINGLE_CONTEXT: u64 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum FlushOp {
    SinglePcid(u16),
    AllNonGlobal,
    MarkStale(u16),
    ReloadCr3,
    Page(u64),
}

fn encode_send_to_lapic(lapic_id: u32, vector: u8) -> Option<(u32, u32)> {
    if lapic_id >= 256 {
        return None;
    }
    Some((lapic_id << 24, (1 << 14) | vector as u32))
}

fn model_invalidate_pcid(
    pcid: u16,
    tags: bool,
    has_invpcid: bool,
    current_pcid: u16,
) -> FlushOp {
    if pcid == 0 || pcid as usize >= COUNT {
        return FlushOp::AllNonGlobal;
    }
    if tags && has_invpcid {
        return FlushOp::SinglePcid(pcid);
    }
    if !tags || current_pcid == pcid {
        FlushOp::ReloadCr3
    } else {
        FlushOp::MarkStale(pcid)
    }
}

struct TlbModel {
    covered: AtomicU32,
    high_lapic: AtomicBool,
    lock: AtomicBool,
    page: AtomicU64,
    generation: AtomicU64,
    owed: AtomicU32,
    served: [AtomicU64; 256],
    target_mask: [AtomicU64; 4],
    /// `0` = broadcast `PAGE`; `1..` = targeted `invalidate_pcid` on `target_mask`.
    target_pcid: AtomicU16,
    sent: AtomicU64,
    lapic_of: [AtomicU32; 256],
    online: AtomicU32,
    core_if0: [Mutex<()>; 256],
    unicast_log: Mutex<Vec<u32>>,
    broadcast_count: AtomicU64,
    flushes: Mutex<Vec<(u32, FlushOp)>>,
}

impl TlbModel {
    fn new(lapic_ids: &[u32]) -> Self {
        let lapic_of = [const { AtomicU32::new(0) }; 256];
        let mut high = false;
        for (i, &id) in lapic_ids.iter().enumerate() {
            lapic_of[i].store(id + 1, Ordering::Release);
            high |= id >= 256;
        }
        Self {
            covered: AtomicU32::new(lapic_ids.len() as u32),
            high_lapic: AtomicBool::new(high),
            lock: AtomicBool::new(false),
            page: AtomicU64::new(0),
            generation: AtomicU64::new(0),
            owed: AtomicU32::new(0),
            served: [const { AtomicU64::new(0) }; 256],
            target_mask: [const { AtomicU64::new(0) }; 4],
            target_pcid: AtomicU16::new(0),
            sent: AtomicU64::new(0),
            lapic_of,
            online: AtomicU32::new(lapic_ids.len() as u32),
            core_if0: [const { Mutex::new(()) }; 256],
            unicast_log: Mutex::new(Vec::new()),
            broadcast_count: AtomicU64::new(0),
            flushes: Mutex::new(Vec::new()),
        }
    }

    fn local_apic_of(&self, core: u32) -> Option<u32> {
        self.lapic_of.get(core as usize)?.load(Ordering::Acquire).checked_sub(1)
    }

    fn service_as(&self, id: usize) -> bool {
        if id >= 256 {
            return false;
        }
        let _if0 = self.core_if0[id].lock().unwrap();
        let generation = self.generation.load(Ordering::Acquire);
        if generation == 0
            || generation & 1 != 0
            || self.served[id].load(Ordering::Relaxed) >= generation
        {
            return false;
        }
        let (pcid, va) = (self.target_pcid.load(Ordering::Acquire), self.page.load(Ordering::Acquire));
        let targeted = pcid == 0
            || (self.target_mask[id / 64].load(Ordering::Acquire) & (1u64 << (id & 63))) != 0;
        core::sync::atomic::fence(Ordering::Acquire);
        if self.generation.load(Ordering::Acquire) != generation {
            return false;
        }
        self.served[id].store(generation, Ordering::Relaxed);
        if !targeted {
            return false;
        }
        let op = if pcid != 0 {
            model_invalidate_pcid(pcid, true, true, pcid)
        } else if va == EVERYTHING {
            FlushOp::AllNonGlobal
        } else {
            FlushOp::Page(va)
        };
        self.flushes.lock().unwrap().push((id as u32, op));
        self.owed.fetch_sub(1, Ordering::AcqRel);
        true
    }

    fn send_shootdown<F>(&self, me: usize, mask: [u64; 4], pcid: u16, va: u64, owed: u32, on_ipi: F)
    where
        F: Fn(usize),
    {
        while self.lock.swap(true, Ordering::Acquire) {
            let _ = self.service_as(me);
            core::hint::spin_loop();
        }
        self.generation.fetch_add(1, Ordering::AcqRel); // ODD: invalidate prior-gen readers.
        self.page.store(va, Ordering::Release);
        self.target_pcid.store(pcid, Ordering::Release);
        for (w, &bits) in self.target_mask.iter().zip(&mask) {
            w.store(bits, Ordering::Release);
        }
        self.owed.store(owed, Ordering::Release);
        let generation = self.generation.fetch_add(1, Ordering::AcqRel) + 1; // EVEN: publish.
        if me < 256 {
            self.served[me].store(generation, Ordering::Relaxed);
        }
        if pcid == 0 {
            self.broadcast_count.fetch_add(1, Ordering::Relaxed);
            for c in 0..self.online.load(Ordering::Acquire) {
                if let Some(id) = self.local_apic_of(c) {
                    if id as usize != me {
                        on_ipi(id as usize);
                    }
                }
            }
        } else {
            for (w, &bits) in mask.iter().enumerate() {
                let mut m = bits;
                while m != 0 {
                    let b = m.trailing_zeros();
                    m &= m - 1;
                    let dst = (w * 64) + b as usize;
                    self.unicast_log.lock().unwrap().push(dst as u32);
                    on_ipi(dst);
                }
            }
        }
        self.sent.fetch_add(1, Ordering::Relaxed);
        if pcid != 0 {
            self.flushes.lock().unwrap().push((me as u32, model_invalidate_pcid(pcid, true, true, pcid)));
        }
        while self.owed.load(Ordering::Acquire) != 0 {
            core::hint::spin_loop();
        }
        self.lock.store(false, Ordering::Release);
    }

    fn flush_view_on_mask_with<F>(&self, me: usize, view_pcid: u16, mut target_mask: [u64; 4], on_ipi: F)
    where
        F: Fn(usize),
    {
        if view_pcid == 0 || self.high_lapic.load(Ordering::Acquire) {
            self.request_with(me, EVERYTHING, on_ipi);
            return;
        }
        if me < 256 {
            target_mask[me / 64] &= !(1u64 << (me & 63));
        }
        let targets: u32 = target_mask.iter().map(|w| w.count_ones()).sum();
        if targets == 0 {
            self.flushes.lock().unwrap().push((me as u32, model_invalidate_pcid(view_pcid, true, true, view_pcid)));
            return;
        }
        self.send_shootdown(me, target_mask, view_pcid, EVERYTHING, targets, on_ipi);
    }

    fn request_with<F>(&self, me: usize, va: u64, on_ipi: F)
    where
        F: Fn(usize),
    {
        self.flushes.lock().unwrap().push((me as u32, if va == EVERYTHING { FlushOp::AllNonGlobal } else { FlushOp::Page(va) }));
        let others = self.covered.load(Ordering::Acquire).saturating_sub(1);
        if others == 0 {
            return;
        }
        self.send_shootdown(me, [0; 4], 0, va, others, on_ipi);
    }
}

fn mask_of(ids: &[u32]) -> [u64; 4] {
    let mut m = [0u64; 4];
    for &id in ids {
        m[(id / 64) as usize] |= 1u64 << (id & 63);
    }
    m
}

#[test]
fn targets_only_remote_bits_across_all_four_words_and_skips_lock_when_empty() {
    let ids = [0, 2, 63, 64, 127, 128, 199, 255];
    let m = TlbModel::new(&ids);

    // Self-only mask: 0 IPIs, 0 SENT, local single-PCID flush only.
    m.flush_view_on_mask_with(64, 5, mask_of(&[64]), |_| panic!("must not send IPI"));
    assert_eq!(m.sent.load(Ordering::Relaxed), 0);
    assert!(m.unicast_log.lock().unwrap().is_empty());
    assert_eq!(*m.flushes.lock().unwrap(), vec![(64, FlushOp::SinglePcid(5))]);

    // Empty mask: 0 IPIs, 0 SENT, local single-PCID flush only.
    m.flushes.lock().unwrap().clear();
    m.flush_view_on_mask_with(0, 3, [0; 4], |_| panic!("must not send IPI"));
    assert_eq!(m.sent.load(Ordering::Relaxed), 0);
    assert_eq!(*m.flushes.lock().unwrap(), vec![(0, FlushOp::SinglePcid(3))]);

    // Targeted remote mask spanning words 0, 2, 3 plus self (64): strips self, sends 3 unicasts.
    m.flushes.lock().unwrap().clear();
    m.flush_view_on_mask_with(64, 9, mask_of(&[2, 64, 128, 255]), |dst| {
        assert!(m.service_as(dst));
    });
    let sent_to: HashSet<u32> = m.unicast_log.lock().unwrap().iter().copied().collect();
    assert_eq!(sent_to, HashSet::from([2, 128, 255]));
    assert_eq!(m.unicast_log.lock().unwrap().len(), 3);
    assert_eq!(m.broadcast_count.load(Ordering::Relaxed), 0);
    assert_eq!(m.sent.load(Ordering::Relaxed), 1);
    assert_eq!(m.owed.load(Ordering::Acquire), 0);
    // TARGET_PCID/TARGET_MASK stay immutable for this completed generation (safe for delayed cores).
    assert_eq!(m.target_pcid.load(Ordering::Acquire), 9);
    assert!(!m.service_as(63), "delayed untargeted core must not decrement OWED after completion");
    assert_eq!(m.owed.load(Ordering::Acquire), 0);

    // Only initiator + targeted cores flushed PCID 9; untargeted cores 0, 63, 127, 199 untouched.
    let flushed: HashSet<(u32, FlushOp)> = m.flushes.lock().unwrap().iter().copied().collect();
    assert_eq!(
        flushed,
        HashSet::from([
            (64, FlushOp::SinglePcid(9)),
            (2, FlushOp::SinglePcid(9)),
            (128, FlushOp::SinglePcid(9)),
            (255, FlushOp::SinglePcid(9)),
        ])
    );

    // Zero PCID passed to flush_view_on_mask falls back to broadcast EVERYTHING (never stale PAGE).
    m.page.store(0x1234_0000, Ordering::Release);
    m.flushes.lock().unwrap().clear();
    m.flush_view_on_mask_with(0, 0, mask_of(&[2]), |dst| {
        assert!(m.service_as(dst));
    });
    assert_eq!(m.broadcast_count.load(Ordering::Relaxed), 1);
    let flushed_zero: HashSet<(u32, FlushOp)> = m.flushes.lock().unwrap().iter().copied().collect();
    assert!(flushed_zero.contains(&(2, FlushOp::AllNonGlobal)));
}

#[test]
fn untargeted_core_spinning_on_lock_never_decrements_owed_and_never_deadlocks() {
    let m = Arc::new(TlbModel::new(&[0, 65, 199]));
    let core1_saw_gen = Arc::new(AtomicBool::new(false));
    let core2_release = Arc::new(AtomicBool::new(false));
    let core2_flushed = Arc::new(AtomicBool::new(false));

    // Core 0 holds LOCK targeting ONLY core 199 (NOT core 65!).
    assert!(!m.lock.swap(true, Ordering::Acquire));
    m.generation.fetch_add(1, Ordering::AcqRel); // ODD
    m.target_pcid.store(7, Ordering::Release);
    for (w, &bits) in m.target_mask.iter().zip(&mask_of(&[199])) {
        w.store(bits, Ordering::Release);
    }
    m.owed.store(1, Ordering::Release);
    let g = m.generation.fetch_add(1, Ordering::AcqRel) + 1; // EVEN
    m.served[0].store(g, Ordering::Relaxed);

    // Core 65 (untargeted) spins calling service_as(65) while contending on LOCK.
    let m1 = Arc::clone(&m);
    let seen1 = Arc::clone(&core1_saw_gen);
    let t1 = std::thread::spawn(move || {
        while m1.lock.swap(true, Ordering::Acquire) {
            assert!(!m1.service_as(65), "untargeted core 65 must never decrement OWED");
            if m1.served[65].load(Ordering::Relaxed) == g {
                seen1.store(true, Ordering::Release);
            }
            core::hint::spin_loop();
        }
        m1.lock.store(false, Ordering::Release);
    });

    while !core1_saw_gen.load(Ordering::Acquire) {
        core::hint::spin_loop();
    }
    assert_eq!(m.owed.load(Ordering::Acquire), 1);

    let m2 = Arc::clone(&m);
    let rel2 = Arc::clone(&core2_release);
    let fl2 = Arc::clone(&core2_flushed);
    let t2 = std::thread::spawn(move || {
        while !rel2.load(Ordering::Acquire) {
            core::hint::spin_loop();
        }
        assert!(m2.service_as(199));
        fl2.store(true, Ordering::Release);
    });
    std::thread::sleep(Duration::from_millis(5));
    assert_eq!(m.owed.load(Ordering::Acquire), 1, "OWED must stay 1 until target core 199 serves");
    core2_release.store(true, Ordering::Release);

    let start = Instant::now();
    while m.owed.load(Ordering::Acquire) != 0 {
        assert!(start.elapsed() < Duration::from_secs(2), "timed out waiting for core 199");
        core::hint::spin_loop();
    }
    m.lock.store(false, Ordering::Release);

    t1.join().unwrap();
    t2.join().unwrap();
    assert!(core2_flushed.load(Ordering::Acquire));
}

#[test]
fn seqlock_r2_p0_targeted_to_broadcast_interleaving_prevents_underflow() {
    // Cores: A=0, B=1, C=2. Gen 2 (even) targets {C} (B is untargeted).
    let m = TlbModel::new(&[0, 1, 2]);
    m.flush_view_on_mask_with(0, 5, mask_of(&[2]), |dst| {
        assert!(m.service_as(dst));
    });
    assert_eq!(m.generation.load(Ordering::Acquire), 2);
    assert_eq!(m.owed.load(Ordering::Acquire), 0);

    // Core B reads even gen == 2 and pauses before reading TARGET_PCID.
    let b_gen = m.generation.load(Ordering::Acquire);
    assert_eq!(b_gen, 2);

    // Core A enters send_shootdown for broadcast G+2: bumps GENERATION -> 3 (ODD),
    // writes TARGET_PCID = 0, OWED = 2 (for B & C), before publishing even gen == 4.
    m.generation.fetch_add(1, Ordering::AcqRel);
    assert_eq!(m.generation.load(Ordering::Acquire), 3);
    m.page.store(0x9000, Ordering::Release);
    m.target_pcid.store(0, Ordering::Release);
    for w in &m.target_mask {
        w.store(0, Ordering::Release);
    }
    m.owed.store(2, Ordering::Release);

    // Core B resumes: reads overwritten TARGET_PCID == 0 (looks targeted!) & va = 0x9000,
    // fence(Acquire), re-checks GENERATION (3 != 2) -> MUST abort without touching SERVED[1] or OWED!
    let (pcid, _va) = (m.target_pcid.load(Ordering::Acquire), m.page.load(Ordering::Acquire));
    assert_eq!(pcid, 0);
    core::sync::atomic::fence(Ordering::Acquire);
    assert_ne!(m.generation.load(Ordering::Acquire), b_gen);
    assert_eq!(m.served[1].load(Ordering::Relaxed), 0);
    assert_eq!(m.owed.load(Ordering::Acquire), 2);
    // An arrival during odd generation 3 must also bail immediately.
    assert!(!m.service_as(1));
    assert_eq!(m.owed.load(Ordering::Acquire), 2);

    // Core A publishes even gen == 4; both B and C serve exactly once, OWED drains cleanly to 0.
    let g4 = m.generation.fetch_add(1, Ordering::AcqRel) + 1;
    assert_eq!(g4, 4);
    m.served[0].store(g4, Ordering::Relaxed);
    assert!(m.service_as(1));
    assert!(m.service_as(2));
    assert!(!m.service_as(1));
    assert_eq!(m.owed.load(Ordering::Acquire), 0);
}

#[test]
fn seqlock_r2_p0_targeted_v1_to_targeted_v2_interleaving_never_flushes_wrong_pcid() {
    // Cores: A=0, B=1, C=2. Gen 2 (even) targets {C} for PCID V1=5 (B is untargeted).
    let m = TlbModel::new(&[0, 1, 2]);
    m.flush_view_on_mask_with(0, 5, mask_of(&[2]), |dst| {
        assert!(m.service_as(dst));
    });
    assert_eq!(m.generation.load(Ordering::Acquire), 2);

    // Core B reads even gen == 2 and pcid = V1 (5), then pauses before reading TARGET_MASK.
    let b_gen = m.generation.load(Ordering::Acquire);
    let b_pcid = m.target_pcid.load(Ordering::Acquire);
    assert_eq!((b_gen, b_pcid), (2, 5));

    // Core A enters send_shootdown for targeted V2=11 on {B}: GENERATION -> 3 (ODD),
    // writes TARGET_PCID = 11, TARGET_MASK = {B}, OWED = 1.
    m.generation.fetch_add(1, Ordering::AcqRel);
    m.target_pcid.store(11, Ordering::Release);
    m.target_mask[0].store(1u64 << 1, Ordering::Release);
    m.owed.store(1, Ordering::Release);

    // Core B resumes: reads overwritten TARGET_MASK ({B}, looks targeted!) with stale b_pcid=5,
    // fence(Acquire), re-checks GENERATION (3 != 2) -> MUST abort without flushing V1 or touching OWED!
    let targeted = (m.target_mask[0].load(Ordering::Acquire) & (1u64 << 1)) != 0;
    assert!(targeted);
    core::sync::atomic::fence(Ordering::Acquire);
    assert_ne!(m.generation.load(Ordering::Acquire), b_gen);
    assert_eq!(m.served[1].load(Ordering::Relaxed), 0);
    assert_eq!(m.owed.load(Ordering::Acquire), 1);

    // Core A publishes even gen == 4; B serves V2=11 cleanly and drains OWED to 0.
    let g4 = m.generation.fetch_add(1, Ordering::AcqRel) + 1;
    assert_eq!(g4, 4);
    m.served[0].store(g4, Ordering::Relaxed);
    m.flushes.lock().unwrap().clear();
    assert!(m.service_as(1));
    assert_eq!(m.owed.load(Ordering::Acquire), 0);
    assert_eq!(*m.flushes.lock().unwrap(), vec![(1, FlushOp::SinglePcid(11))]);
}

#[test]
fn concurrent_four_core_mixed_targeted_and_broadcast_shootdowns_never_deadlock() {
    let ids = [0usize, 65, 130, 199];
    let m = Arc::new(TlbModel::new(&[0, 65, 130, 199]));
    let pending = Arc::new([const { AtomicU32::new(0) }; 4]);

    let mut handles = Vec::new();
    for (idx, &me) in ids.iter().enumerate() {
        let m = Arc::clone(&m);
        let p = Arc::clone(&pending);
        handles.push(std::thread::spawn(move || {
            for round in 0..80u32 {
                if p[idx].swap(0, Ordering::AcqRel) != 0 {
                    let _ = m.service_as(me);
                }
                let on_ipi = |dst: usize| {
                    let di = ids.iter().position(|&x| x == dst).unwrap();
                    p[di].fetch_add(1, Ordering::Release);
                    let _ = m.service_as(dst);
                };
                if round % 4 == 0 {
                    m.request_with(me, 0x2000 * (round as u64 + 1), on_ipi);
                } else {
                    let peer = ids[(idx + 1 + (round as usize % 3)) % ids.len()];
                    m.flush_view_on_mask_with(me, (round % 12 + 1) as u16, mask_of(&[me as u32, peer as u32]), on_ipi);
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(m.owed.load(Ordering::Acquire), 0);
    assert!(!m.lock.load(Ordering::Acquire));
    assert_eq!(m.broadcast_count.load(Ordering::Relaxed), 4 * 20);
    assert_eq!(m.sent.load(Ordering::Relaxed), 4 * 80);
}

#[test]
fn high_lapic_falls_back_to_broadcast_and_guards_bounds() {
    let m = TlbModel::new(&[0, 1]);
    m.high_lapic.store(true, Ordering::Release);

    // flush_view_on_mask MUST fall back to broadcast (request(EVERYTHING)) when HIGH_LAPIC is set.
    m.flush_view_on_mask_with(0, 4, mask_of(&[1]), |dst| {
        assert!(m.service_as(dst));
    });
    assert_eq!(m.broadcast_count.load(Ordering::Relaxed), 1);
    assert!(m.unicast_log.lock().unwrap().is_empty());

    // Any lapic_id >= 256 returns safely without panicking.
    assert!(!m.service_as(256));
    assert!(!m.service_as(511));

    // Honest xAPIC ICR encoding check: drops >= 256 without truncating.
    assert_eq!(encode_send_to_lapic(199, VECTOR), Some((199 << 24, (1 << 14) | 0xF0)));
    assert_eq!(encode_send_to_lapic(256, VECTOR), None);
}

#[test]
fn invpcid_single_context_and_fallbacks() {
    assert_eq!(INVPCID_SINGLE_CONTEXT, 1);
    assert_eq!(model_invalidate_pcid(5, true, true, 2), FlushOp::SinglePcid(5));
    assert_eq!(model_invalidate_pcid(5, true, true, 5), FlushOp::SinglePcid(5));
    assert_eq!(model_invalidate_pcid(5, true, false, 5), FlushOp::ReloadCr3);
    assert_eq!(model_invalidate_pcid(5, true, false, 2), FlushOp::MarkStale(5));
    assert_eq!(model_invalidate_pcid(5, false, false, 0), FlushOp::ReloadCr3);
    assert_eq!(model_invalidate_pcid(0, true, true, 5), FlushOp::AllNonGlobal);
    assert_eq!(model_invalidate_pcid(COUNT as u16, true, true, 5), FlushOp::AllNonGlobal);
}

#[test]
fn kernel_source_invariants_preserve_security_and_targeted_protocol() {
    let apic = std::fs::read_to_string("kernel/src/apic.rs").expect("read apic.rs");
    let smp = std::fs::read_to_string("kernel/src/smp.rs").expect("read smp.rs");
    let views = std::fs::read_to_string("kernel/src/views.rs").expect("read views.rs");

    // 1. Honest xAPIC-ID-safe unicast helper (< 256 guard, no unreachable x2APIC MSR mismatch).
    let send_lapic = apic
        .split("pub fn send_to_lapic(")
        .nth(1)
        .expect("apic::send_to_lapic must exist")
        .split("pub fn send_to_core(")
        .next()
        .unwrap();
    assert!(send_lapic.contains("if lapic_id < 256"));
    assert!(send_lapic.contains("send_icr("));
    assert!(!apic.contains("Msr::new(0x830)"));
    assert!(!apic.contains("x2apic_enabled"));
    let send_core = apic
        .split("pub fn send_to_core(")
        .nth(1)
        .unwrap()
        .split("pub unsafe fn ioapic_snapshot(")
        .next()
        .unwrap();
    assert!(send_core.contains("send_to_lapic(id, vector)"));

    // 2. smp::tlb targeted protocol + HIGH_LAPIC + id >= 256 bounds guard + ABA re-check.
    assert!(smp.contains("pub static HIGH_LAPIC: AtomicBool"));
    assert!(smp.contains("bsp_id >= 256 || smp.cpus().iter().any(|c| c.lapic_id >= 256)"));
    assert!(!smp.contains("SERVED_HIGH"));
    let service_body = smp
        .split("pub fn service()")
        .nth(1)
        .expect("smp::tlb::service must exist")
        .split("pub fn flush(")
        .next()
        .unwrap();
    assert!(service_body.contains("id >= 256"));
    assert!(service_body.contains("generation & 1 != 0"));
    assert!(service_body.contains("TARGET_PCID.load(Ordering::Acquire)"));
    assert!(service_body.contains("TARGET_MASK[id / 64]"));
    assert!(service_body.contains("core::sync::atomic::fence(Ordering::Acquire);"));
    assert!(service_body.contains("if GENERATION.load(Ordering::Acquire) != generation { return; }"));
    assert!(service_body.contains("invalidate_pcid(pcid)"));

    let targeted_body = smp
        .split("pub fn flush_view_on_mask(")
        .nth(1)
        .expect("smp::tlb::flush_view_on_mask must exist")
        .split("pub fn sent()")
        .next()
        .unwrap();
    assert!(targeted_body.contains("HIGH_LAPIC.load(Ordering::Acquire)"));
    assert!(targeted_body.contains("targets == 0 ||"));
    assert!(targeted_body.contains("send_shootdown(me, target_mask, view_pcid, EVERYTHING, targets)"));
    let helper_body = targeted_body
        .split("fn send_shootdown(")
        .nth(1)
        .expect("smp::tlb::send_shootdown must exist");
    assert!(helper_body.contains("GENERATION.fetch_add(1, Ordering::AcqRel); // ODD"));
    assert!(helper_body.contains("crate::apic::send_to_lapic(w as u32 * 64 + b, VECTOR)"));
    assert!(helper_body.contains("if me < 256 { SERVED[me].store(generation, Ordering::Relaxed); }"));
    let targeted_only = targeted_body.split("pub fn forget_all()").next().unwrap();
    assert!(!targeted_only.contains("send_to_others"));

    // 3. views.rs security boundary: flush_open targets; close STILL broadcasts everywhere.
    let flush_open_body = views
        .split("pub fn flush_open(")
        .nth(1)
        .unwrap()
        .split("pub fn active_view(")
        .next()
        .unwrap();
    assert!(flush_open_body.contains("HIGH_LAPIC.load(A)"));
    assert!(flush_open_body.contains("flush_view_on_mask(view as u16, target)"));
    assert!(!flush_open_body.contains("flush_everywhere();\n    x86_64"));

    let close_body = views
        .split("pub fn close(")
        .nth(1)
        .unwrap()
        .split("pub fn mirror(")
        .next()
        .unwrap();
    assert!(close_body.contains("flush_everywhere()"));
    assert!(!close_body.contains("flush_view_on_mask"));
    assert!(!close_body.contains("VIEW_ACTIVE_CORES"));

    assert!(views.contains("const INVPCID_SINGLE_CONTEXT: u64 = 1;"));
    let inv_pcid_body = views
        .split("pub fn invalidate_pcid(")
        .nth(1)
        .unwrap()
        .split("pub fn invalidate(")
        .next()
        .unwrap();
    assert!(inv_pcid_body.contains("invpcid(INVPCID_SINGLE_CONTEXT, pcid as u64, 0)"));
}
