// SPDX-License-Identifier: GPL-3.0-only
//! Standalone host verification for W6-S2 (Targeted TLB Shootdowns via
//! `VIEW_ACTIVE_CORES`, APIC-ID-safe unicast IPIs, `INVPCID_SINGLE_CONTEXT`,
//! and x2APIC `>= 256` bounds guards).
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IcrWrite {
    X2Apic { msr: u32, val: u64 },
    XApic { hi: u32, lo: u32 },
}

fn encode_send_to_lapic(x2apic: bool, lapic_id: u32, vector: u8) -> Option<IcrWrite> {
    let lo = (1 << 14) | vector as u32;
    if x2apic {
        Some(IcrWrite::X2Apic {
            msr: 0x830,
            val: ((lapic_id as u64) << 32) | lo as u64,
        })
    } else if lapic_id < 256 {
        Some(IcrWrite::XApic { hi: lapic_id << 24, lo })
    } else {
        None
    }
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
    if !tags {
        return FlushOp::ReloadCr3;
    }
    if has_invpcid {
        return FlushOp::SinglePcid(pcid);
    }
    if current_pcid == pcid {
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
    served_high: [AtomicU64; 256],
    target_mask: [AtomicU64; 4],
    target_all: AtomicBool,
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
            served_high: [const { AtomicU64::new(0) }; 256],
            target_mask: [const { AtomicU64::new(0) }; 4],
            target_all: AtomicBool::new(false),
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

    fn served_slot(&self, id: u32) -> Option<&AtomicU64> {
        if (id as usize) < 256 {
            return Some(&self.served[id as usize]);
        }
        let n = self.online.load(Ordering::Acquire).min(256);
        let c = (0..n).find(|&c| self.local_apic_of(c) == Some(id))?;
        Some(&self.served_high[c as usize])
    }

    fn service_as(&self, id: u32) -> bool {
        let _if0 = (id < 256).then(|| self.core_if0[id as usize].lock().unwrap());
        let generation = self.generation.load(Ordering::Acquire);
        if generation == 0 {
            return false;
        }
        let Some(slot) = self.served_slot(id) else {
            return false;
        };
        if slot.load(Ordering::Relaxed) >= generation {
            return false;
        }
        let targeted = self.target_all.load(Ordering::Acquire)
            || ((id as usize) < 256
                && (self.target_mask[(id / 64) as usize].load(Ordering::Acquire)
                    & (1u64 << (id & 63)))
                    != 0);
        if self.generation.load(Ordering::Acquire) != generation {
            return false;
        }
        slot.store(generation, Ordering::Relaxed);
        if !targeted {
            return false;
        }
        let pcid = self.target_pcid.load(Ordering::Acquire);
        let op = if pcid != 0 {
            model_invalidate_pcid(pcid, true, true, pcid)
        } else {
            let va = self.page.load(Ordering::Acquire);
            if va == EVERYTHING { FlushOp::AllNonGlobal } else { FlushOp::Page(va) }
        };
        self.flushes.lock().unwrap().push((id, op));
        self.owed.fetch_sub(1, Ordering::AcqRel);
        true
    }

    /// Simulates the stale-generation read paused before the re-check in `service()`.
    fn service_with_stale_gen(&self, id: u32, stale_gen: u64) -> bool {
        let Some(slot) = self.served_slot(id) else {
            return false;
        };
        if slot.load(Ordering::Relaxed) >= stale_gen {
            return false;
        }
        let targeted = self.target_all.load(Ordering::Acquire)
            || ((id as usize) < 256
                && (self.target_mask[(id / 64) as usize].load(Ordering::Acquire)
                    & (1u64 << (id & 63)))
                    != 0);
        if self.generation.load(Ordering::Acquire) != stale_gen {
            return false;
        }
        slot.store(stale_gen, Ordering::Relaxed);
        if !targeted {
            return false;
        }
        self.owed.fetch_sub(1, Ordering::AcqRel);
        true
    }

    fn flush_view_on_mask_with<F>(&self, me: u32, view_pcid: u16, mut target_mask: [u64; 4], on_ipi: F)
    where
        F: Fn(u32),
    {
        if self.high_lapic.load(Ordering::Acquire) {
            self.request_with(me, EVERYTHING, on_ipi);
            return;
        }
        if (me as usize) < 256 {
            target_mask[(me / 64) as usize] &= !(1u64 << (me & 63));
        }
        let targets: u32 = target_mask.iter().map(|w| w.count_ones()).sum();
        if targets == 0 {
            self.flushes.lock().unwrap().push((me, model_invalidate_pcid(view_pcid, true, true, view_pcid)));
            return;
        }
        while self.lock.swap(true, Ordering::Acquire) {
            let _ = self.service_as(me);
            core::hint::spin_loop();
        }
        self.target_all.store(false, Ordering::Release);
        self.target_pcid.store(view_pcid, Ordering::Release);
        if view_pcid == 0 {
            self.page.store(EVERYTHING, Ordering::Release);
        }
        for (w, &bits) in self.target_mask.iter().zip(&target_mask) {
            w.store(bits, Ordering::Release);
        }
        self.owed.store(targets, Ordering::Release);
        let generation = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        if let Some(slot) = self.served_slot(me) {
            slot.store(generation, Ordering::Relaxed);
        }
        for (w, &bits) in target_mask.iter().enumerate() {
            let mut m = bits;
            while m != 0 {
                let b = m.trailing_zeros();
                m &= m - 1;
                let dst = (w as u32) * 64 + b;
                self.unicast_log.lock().unwrap().push(dst);
                on_ipi(dst);
            }
        }
        self.sent.fetch_add(1, Ordering::Relaxed);
        self.flushes.lock().unwrap().push((me, model_invalidate_pcid(view_pcid, true, true, view_pcid)));
        while self.owed.load(Ordering::Acquire) != 0 {
            core::hint::spin_loop();
        }
        for w in &self.target_mask {
            w.store(0, Ordering::Release);
        }
        self.target_pcid.store(0, Ordering::Release);
        self.lock.store(false, Ordering::Release);
    }

    fn request_with<F>(&self, me: u32, va: u64, on_ipi: F)
    where
        F: Fn(u32),
    {
        self.flushes.lock().unwrap().push((me, if va == EVERYTHING { FlushOp::AllNonGlobal } else { FlushOp::Page(va) }));
        let others = self.covered.load(Ordering::Acquire).saturating_sub(1);
        if others == 0 {
            return;
        }
        while self.lock.swap(true, Ordering::Acquire) {
            let _ = self.service_as(me);
            core::hint::spin_loop();
        }
        self.page.store(va, Ordering::Release);
        self.target_all.store(true, Ordering::Release);
        self.target_pcid.store(0, Ordering::Release);
        for w in &self.target_mask {
            w.store(0, Ordering::Release);
        }
        self.owed.store(others, Ordering::Release);
        let generation = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        if let Some(slot) = self.served_slot(me) {
            slot.store(generation, Ordering::Relaxed);
        }
        self.broadcast_count.fetch_add(1, Ordering::Relaxed);
        self.sent.fetch_add(1, Ordering::Relaxed);
        for c in 0..self.online.load(Ordering::Acquire) {
            if let Some(id) = self.local_apic_of(c) {
                if id != me {
                    on_ipi(id);
                }
            }
        }
        while self.owed.load(Ordering::Acquire) != 0 {
            core::hint::spin_loop();
        }
        self.target_all.store(false, Ordering::Release);
        self.lock.store(false, Ordering::Release);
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
    assert_eq!(m.target_pcid.load(Ordering::Acquire), 0);
    assert!(m.target_mask.iter().all(|w| w.load(Ordering::Acquire) == 0));

    // Only initiator + targeted cores flushed PCID 9; untargeted cores 0, 63, 127, 199 were untouched.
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

    // Zero PCID passed to flush_view_on_mask falls back to AllNonGlobal (never stale PAGE).
    m.page.store(0x1234_0000, Ordering::Release);
    m.flushes.lock().unwrap().clear();
    m.flush_view_on_mask_with(0, 0, mask_of(&[2]), |dst| {
        assert!(m.service_as(dst));
    });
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
    m.target_all.store(false, Ordering::Release);
    m.target_pcid.store(7, Ordering::Release);
    for (w, &bits) in m.target_mask.iter().zip(&mask_of(&[199])) {
        w.store(bits, Ordering::Release);
    }
    m.owed.store(1, Ordering::Release);
    let g = m.generation.fetch_add(1, Ordering::AcqRel) + 1;
    m.served[0].store(g, Ordering::Relaxed);

    // Core 65 (untargeted) spins calling service_as(65) while contending on LOCK.
    let m1 = Arc::clone(&m);
    let seen1 = Arc::clone(&core1_saw_gen);
    let t1 = std::thread::spawn(move || {
        while m1.lock.swap(true, Ordering::Acquire) {
            let dec = m1.service_as(65);
            assert!(!dec, "untargeted core 65 must never decrement OWED");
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
    // Even after untargeted core 65 marked SERVED[65] = g, OWED MUST still be 1!
    assert_eq!(m.owed.load(Ordering::Acquire), 1);

    // Core 199 (the real target) flushes and decrements OWED -> 0.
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
    for w in &m.target_mask {
        w.store(0, Ordering::Release);
    }
    m.target_pcid.store(0, Ordering::Release);
    m.lock.store(false, Ordering::Release);

    t1.join().unwrap();
    t2.join().unwrap();
    assert!(core2_flushed.load(Ordering::Acquire));
}

#[test]
fn stale_generation_recheck_prevents_aba_misaccounting() {
    let m = TlbModel::new(&[0, 5, 9]);
    // Generation 1 targets ONLY core 9 (core 5 is untargeted and observes stale_gen = 1).
    let stale_gen = 1u64;
    m.target_all.store(false, Ordering::Release);
    m.target_mask[0].store(1u64 << 9, Ordering::Release);
    m.owed.store(1, Ordering::Release);
    m.generation.store(stale_gen, Ordering::Release);
    // Gen 1 completes on core 9, then Gen 2 starts targeting core 5!
    assert!(m.service_as(9));
    assert_eq!(m.owed.load(Ordering::Acquire), 0);
    m.target_pcid.store(11, Ordering::Release);
    m.target_mask[0].store(1u64 << 5, Ordering::Release);
    m.owed.store(1, Ordering::Release);
    m.generation.store(2, Ordering::Release);

    // Core 5 resumes with stale_gen = 1 -> re-check catches generation 2 != 1!
    assert!(!m.service_with_stale_gen(5, stale_gen));
    assert_eq!(m.owed.load(Ordering::Acquire), 1);
    assert_eq!(m.served[5].load(Ordering::Relaxed), 0);

    // Normal service_as(5) then properly flushes PCID 11 for gen 2 and drains OWED.
    assert!(m.service_as(5));
    assert_eq!(m.owed.load(Ordering::Acquire), 0);
    assert!(m.flushes.lock().unwrap().contains(&(5, FlushOp::SinglePcid(11))));
}

#[test]
fn concurrent_four_core_mixed_targeted_and_broadcast_shootdowns_never_deadlock() {
    let ids = [0u32, 65, 130, 199];
    let m = Arc::new(TlbModel::new(&ids));
    let pending = Arc::new([const { AtomicU32::new(0) }; 4]);

    let mut handles = Vec::new();
    for (idx, &me) in ids.iter().enumerate() {
        let m = Arc::clone(&m);
        let p = Arc::clone(&pending);
        handles.push(std::thread::spawn(move || {
            for round in 0..80u32 {
                // Drain any pending IPI targeted at this core before starting next op.
                if p[idx].swap(0, Ordering::AcqRel) != 0 {
                    let _ = m.service_as(me);
                }
                let on_ipi = |dst: u32| {
                    let di = ids.iter().position(|&x| x == dst).unwrap();
                    p[di].fetch_add(1, Ordering::Release);
                    let _ = m.service_as(dst);
                };
                if round % 4 == 0 {
                    m.request_with(me, 0x2000 * (round as u64 + 1), on_ipi);
                } else {
                    let peer = ids[(idx + 1 + (round as usize % 3)) % ids.len()];
                    m.flush_view_on_mask_with(me, (round % 12 + 1) as u16, mask_of(&[me, peer]), on_ipi);
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(m.owed.load(Ordering::Acquire), 0);
    assert!(!m.lock.load(Ordering::Acquire));
    assert!(m.broadcast_count.load(Ordering::Relaxed) == 4 * 20);
    assert_eq!(m.sent.load(Ordering::Relaxed), 4 * 80);
}

#[test]
fn high_x2apic_id_falls_back_to_broadcast_and_never_panics_or_collides() {
    let m = TlbModel::new(&[0, 1, 300]);
    assert!(m.high_lapic.load(Ordering::Acquire));

    // flush_view_on_mask MUST fall back to broadcast (request(EVERYTHING)).
    m.flush_view_on_mask_with(0, 4, mask_of(&[1]), |dst| {
        assert!(m.service_as(dst));
    });
    assert_eq!(m.broadcast_count.load(Ordering::Relaxed), 1);
    assert!(m.unicast_log.lock().unwrap().is_empty());
    // Core 1 (SERVED[1]) and high-APIC core 300 (SERVED_HIGH[2]) do not collide.
    assert_eq!(m.served[1].load(Ordering::Relaxed), 1);
    assert_eq!(m.served_high[2].load(Ordering::Relaxed), 1);
    assert_eq!(m.served_high[1].load(Ordering::Relaxed), 0);

    // Unmapped high APIC ID (511) returns cleanly without panicking.
    assert!(!m.service_as(511));

    // x2APIC vs xAPIC ICR encoding check.
    assert_eq!(
        encode_send_to_lapic(true, 0x1234_5678, VECTOR),
        Some(IcrWrite::X2Apic { msr: 0x830, val: (0x1234_5678u64 << 32) | (1 << 14) | 0xF0 })
    );
    assert_eq!(
        encode_send_to_lapic(false, 199, VECTOR),
        Some(IcrWrite::XApic { hi: 199 << 24, lo: (1 << 14) | 0xF0 })
    );
    assert_eq!(encode_send_to_lapic(false, 256, VECTOR), None);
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

    // 1. APIC-ID-safe unicast helper (x2APIC MSR 0x830 + xAPIC MMIO < 256 guard).
    let send_lapic = apic
        .split("pub fn send_to_lapic(")
        .nth(1)
        .expect("apic::send_to_lapic must exist")
        .split("pub fn send_to_core(")
        .next()
        .unwrap();
    assert!(send_lapic.contains("Msr::new(0x830)"));
    assert!(send_lapic.contains("lapic_id < 256"));
    assert!(send_lapic.contains("send_icr("));
    assert!(apic.contains("x2apic_enabled()") && apic.contains("Msr::new(0x1B)"));
    let send_core = apic
        .split("pub fn send_to_core(")
        .nth(1)
        .unwrap()
        .split("pub unsafe fn ioapic_snapshot(")
        .next()
        .unwrap();
    assert!(send_core.contains("send_to_lapic(id, vector)"));

    // 2. smp::tlb targeted protocol + HIGH_LAPIC + < 256 bounds guard + ABA re-check.
    assert!(smp.contains("pub static HIGH_LAPIC: AtomicBool"));
    assert!(smp.contains("bsp_id >= 256 || smp.cpus().iter().any(|c| c.lapic_id >= 256)"));
    assert!(smp.contains("SERVED_HIGH"));
    let service_body = smp
        .split("pub fn service()")
        .nth(1)
        .expect("smp::tlb::service must exist")
        .split("pub fn flush(")
        .next()
        .unwrap();
    assert!(service_body.contains("served_slot(id)"));
    assert!(service_body.contains("TARGET_ALL.load(Ordering::Acquire)"));
    assert!(service_body.contains("TARGET_MASK[(id / 64) as usize]"));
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
    assert!(targeted_body.contains("if targets == 0 { crate::views::invalidate_pcid(view_pcid); return; }"));
    assert!(targeted_body.contains("send_shootdown(me, false, target_mask, view_pcid, EVERYTHING, targets)"));
    let helper_body = targeted_body
        .split("fn send_shootdown(")
        .nth(1)
        .expect("smp::tlb::send_shootdown must exist");
    assert!(helper_body.contains("crate::apic::send_to_lapic((w as u32) * 64 + b, VECTOR)"));
    assert!(helper_body.contains("TARGET_ALL.store(false, Ordering::Release);"));
    assert!(helper_body.contains("TARGET_PCID.store(0, Ordering::Release);"));
    assert!(helper_body.contains("for w in &TARGET_MASK { w.store(0, Ordering::Release); }"));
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
    assert!(flush_open_body.contains("invalidate_pcid(view as u16)"));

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
