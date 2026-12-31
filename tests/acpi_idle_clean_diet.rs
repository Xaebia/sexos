// SPDX-License-Identifier: GPL-3.0-only
//! Standalone host verification for `kernel/src/hal/acpi.rs` idle hot-path & compaction:
//! 1. 64-byte cache-line isolation of `CoreIdle` (zero cross-core false sharing, separate from `MONITOR_LINES`).
//! 2. Lock-free `profile_apply_local` epoch fast-path (zero `LOCK XCHG`, multi-core propagation, wraparound).
//! 3. 500 ms Tiger Lake residency MSR sampling gate (`0x3FC..=0x3FE`).
//! 4. Bit-exact equivalence of compacted `pack_pkg_power_limit`, `pci_op`, `hw_rw!`, and `S3_MSRS`.
//! 5. Source wiring & preserved anchor checks on `kernel/src/hal/acpi.rs`.
//!
//! Compile & run:
//!   rustc --edition=2021 --test -O -D warnings -D dangerous_implicit_autorefs tests/acpi_idle_clean_diet.rs -o /tmp/acpi_idle_clean_diet
//!   /tmp/acpi_idle_clean_diet

use std::mem::{align_of, size_of};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const MAX_IDLE_STATES: usize = 6;
const RESIDENCY_SAMPLE_MS: u64 = 500;
const PL_MASK: u64 = 0x7FFF | (0x7FFF << 32);

#[repr(align(64))]
struct Line([AtomicU64; 8]);

#[repr(align(64))]
struct CoreIdleModel {
    profile_epoch: AtomicU32,
    phys_core: AtomicU32,
    last_residency_ms: AtomicU64,
    residency: [AtomicU64; 3],
    usage: [AtomicU64; MAX_IDLE_STATES + 1],
    history: Mutex<[u32; 8]>,
}

impl CoreIdleModel {
    fn new() -> Self {
        Self {
            profile_epoch: AtomicU32::new(0),
            phys_core: AtomicU32::new(u32::MAX),
            last_residency_ms: AtomicU64::new(0),
            residency: [const { AtomicU64::new(0) }; 3],
            usage: [const { AtomicU64::new(0) }; MAX_IDLE_STATES + 1],
            history: Mutex::new([0; 8]),
        }
    }

    fn sample_residency(&self, now_ms: u64, mut read_msr: impl FnMut(u32) -> u64) -> bool {
        if now_ms.saturating_sub(self.last_residency_ms.load(Ordering::Relaxed))
            < RESIDENCY_SAMPLE_MS
        {
            return false;
        }
        self.last_residency_ms.store(now_ms, Ordering::Relaxed);
        for (s, m) in self.residency.iter().zip([0x3FCu32, 0x3FD, 0x3FE]) {
            s.store(read_msr(m), Ordering::Relaxed);
        }
        true
    }
}

struct ProfileCluster {
    epoch: AtomicU32,
    profile: AtomicU8,
    sleeping: AtomicBool,
    epp_msr: AtomicU32,
    cores: Vec<CoreIdleModel>,
    applied_epp: Vec<AtomicU64>,
    msr_writes: AtomicUsize,
}

impl ProfileCluster {
    fn new(n: usize, msr: u32) -> Self {
        Self {
            epoch: AtomicU32::new(0),
            profile: AtomicU8::new(1),
            sleeping: AtomicBool::new(false),
            epp_msr: AtomicU32::new(msr),
            cores: (0..n).map(|_| CoreIdleModel::new()).collect(),
            applied_epp: (0..n).map(|_| AtomicU64::new(0x80)).collect(),
            msr_writes: AtomicUsize::new(0),
        }
    }

    fn current_epp(&self) -> u64 {
        const EPP: [u8; 3] = [0x00, 0x80, 0xC0];
        if self.sleeping.load(Ordering::Relaxed) {
            0xFF
        } else {
            EPP[self.profile.load(Ordering::Relaxed) as usize % 3] as u64
        }
    }

    /// Mirrors `profile_apply_local()`: read-only fast path, single-writer Release store.
    fn apply_local(&self, core: usize) -> bool {
        let ep = self.epoch.load(Ordering::Acquire);
        let slot = &self.cores[core].profile_epoch;
        if slot.load(Ordering::Relaxed) == ep {
            return false;
        }
        if self.epp_msr.load(Ordering::Relaxed) != 0 {
            self.applied_epp[core].store(self.current_epp(), Ordering::Relaxed);
            self.msr_writes.fetch_add(1, Ordering::Relaxed);
        }
        slot.store(ep, Ordering::Release);
        true
    }

    fn set_profile(&self, core: usize, prof: u8) {
        self.profile.store(prof, Ordering::Release);
        self.epoch.fetch_add(1, Ordering::AcqRel);
        self.apply_local(core);
    }
}

fn pack_pkg_power_limit(base: u64, unit: u64, pl1_w: u64, pl2_w: u64, clamp: bool) -> u64 {
    let (shift, flags) = (unit & 0xF, (1u64 << 15) | ((clamp as u64) << 16));
    let half = |watts: u64, cur: u64| {
        let lim = (watts << shift).min(0x7FFF);
        (if clamp && cur != 0 { cur.min(lim) } else { lim }) | flags
    };
    (base & !PL_MASK) | half(pl1_w, base & 0x7FFF) | (half(pl2_w, (base >> 32) & 0x7FFF) << 32)
}

fn reference_pl1_clamp(boot: u64, unit: u64) -> u64 {
    let pwr_unit = unit & 0xF;
    let pl1_15w = (15u64 << pwr_unit).min(0x7FFF);
    let pl2_25w = (25u64 << pwr_unit).min(0x7FFF);
    let cur_pl1 = boot & 0x7FFF;
    let cur_pl2 = (boot >> 32) & 0x7FFF;
    let new_pl1 = if cur_pl1 == 0 { pl1_15w } else { cur_pl1.min(pl1_15w) };
    let new_pl2 = if cur_pl2 == 0 { pl2_25w } else { cur_pl2.min(pl2_25w) };
    (boot & !(0x7FFF | (0x7FFF << 32)))
        | new_pl1
        | (1 << 15)
        | (1 << 16)
        | (new_pl2 << 32)
        | (1 << 47)
        | (1 << 48)
}

fn reference_cpu_cap(fw: u64, unit: u64, watts: u8) -> u64 {
    let u = unit & 0xF;
    let lim = |w: u64| (w << u).min(0x7FFF);
    (fw & !(0x7FFF | 0x7FFF << 32))
        | lim(watts as u64)
        | (1 << 15)
        | ((lim(watts as u64) | (1 << 15)) << 32)
}

#[test]
fn core_idle_is_cache_line_isolated_and_separate_from_monitor_lines() {
    assert_eq!(align_of::<CoreIdleModel>(), 64);
    assert_eq!(size_of::<CoreIdleModel>() % 64, 0);
    assert_eq!(align_of::<Line>(), 64);
    assert_eq!(size_of::<Line>(), 64);

    let monitor = [const { Line([const { AtomicU64::new(0) }; 8]) }; 2];
    let cores: [CoreIdleModel; 4] = std::array::from_fn(|_| CoreIdleModel::new());
    for (i, c) in cores.iter().enumerate() {
        c.phys_core.store(i as u32, Ordering::Release);
        assert_eq!(c.phys_core.load(Ordering::Acquire), i as u32);
        let u = &c.usage[0];
        u.store(u.load(Ordering::Relaxed).wrapping_add(1), Ordering::Relaxed);
        assert_eq!(c.usage[0].load(Ordering::Relaxed), 1);
        c.history.lock().unwrap()[0] = 42;
        assert_eq!(c.history.lock().unwrap()[0], 42);
    }
    assert_eq!(monitor[0].0[0].load(Ordering::Relaxed), 0);
    assert_ne!(
        (&monitor[0] as *const Line as usize) >> 6,
        (&cores[0] as *const CoreIdleModel as usize) >> 6
    );
    for w in cores.windows(2) {
        let a = &w[0] as *const CoreIdleModel as usize;
        let b = &w[1] as *const CoreIdleModel as usize;
        assert_eq!(a & 63, 0);
        assert_eq!(b & 63, 0);
        assert!(b - a >= 64 && (b - a) % 64 == 0);
        assert_ne!(a >> 6, b >> 6);
    }
}

#[test]
fn pci_op_preserves_legacy_masking_and_write_zero_return() {
    fn pci_mask(bytes: u8) -> u32 {
        match bytes { 0 => 0, 1 => 0xFF, 2 => 0xFFFF, _ => u32::MAX }
    }
    fn pci_op_model(seg: u16, offset: u16, bytes: u8, write: Option<u32>, reg: &mut u32) -> u32 {
        if bytes == 0 { return 0; }
        if seg != 0 || offset >= 256 { return if write.is_some() { 0 } else { u32::MAX }; }
        let (shift, mask) = ((offset & 3) * 8, pci_mask(bytes));
        let old = if write.is_some() && bytes == 4 { 0 } else { *reg };
        match write {
            Some(v) => { *reg = (old & !(mask << shift)) | ((v & mask) << shift); 0 }
            None => (old >> shift) & mask,
        }
    }
    let mut reg = 0x1122_3344u32;
    assert_eq!(pci_op_model(1, 0, 4, None, &mut reg), u32::MAX);
    assert_eq!(pci_op_model(1, 0, 4, Some(0xDEAD), &mut reg), 0);
    assert_eq!(pci_op_model(0, 256, 2, Some(0xBEEF), &mut reg), 0);
    assert_eq!(pci_op_model(0, 1, 1, None, &mut reg), 0x33);
    assert_eq!(pci_op_model(0, 1, 1, Some(0xAA), &mut reg), 0);
    assert_eq!(reg, 0x1122_AA44);
    assert_eq!(pci_op_model(0, 0, 4, Some(0xCAFE_BABE), &mut reg), 0);
    assert_eq!(reg, 0xCAFE_BABE);
}

#[test]
fn profile_epoch_fast_path_eliminates_steady_state_writes_and_handles_wraparound() {
    let c = ProfileCluster::new(16, 0x774);
    // Steady-state boot epoch (0): zero MSR writes across 16 cores × 1000 idles.
    for _ in 0..1000 {
        for core in 0..16 {
            assert!(!c.apply_local(core));
        }
    }
    assert_eq!(c.msr_writes.load(Ordering::Relaxed), 0);

    // Profile switch on core 3: core 3 applies immediately, remaining 15 apply once on idle.
    c.set_profile(3, 2); // saver -> 0xC0
    assert_eq!(c.msr_writes.load(Ordering::Relaxed), 1);
    assert!(!c.apply_local(3));
    for core in 0..16 {
        let applied = c.apply_local(core);
        assert_eq!(applied, core != 3);
        assert_eq!(c.applied_epp[core].load(Ordering::Relaxed), 0xC0);
    }
    assert_eq!(c.msr_writes.load(Ordering::Relaxed), 16);
    // Steady state again: zero writes.
    for core in 0..16 {
        assert!(!c.apply_local(core));
    }
    assert_eq!(c.msr_writes.load(Ordering::Relaxed), 16);

    // Wraparound u32::MAX -> 0 still triggers apply on every core.
    c.epoch.store(u32::MAX, Ordering::SeqCst);
    for core in 0..16 {
        assert!(c.apply_local(core));
    }
    c.set_profile(0, 0); // wraps epoch to 0, EPP -> 0x00
    assert_eq!(c.epoch.load(Ordering::Acquire), 0);
    for core in 1..16 {
        assert!(c.apply_local(core));
        assert_eq!(c.applied_epp[core].load(Ordering::Relaxed), 0x00);
    }

    // No-MSR platform (epp_msr == 0): epoch slot still advances so slow path runs only once.
    let no_msr = ProfileCluster::new(4, 0);
    no_msr.set_profile(0, 2);
    assert!(!no_msr.apply_local(0));
    assert!(no_msr.apply_local(1));
    assert!(!no_msr.apply_local(1));
    assert_eq!(no_msr.msr_writes.load(Ordering::Relaxed), 0);
}

#[test]
fn concurrent_profile_epoch_updates_always_converge_to_latest() {
    let c = Arc::new(ProfileCluster::new(4, 0x774));
    let mut workers = Vec::new();
    for core in 1..4usize {
        let cc = Arc::clone(&c);
        workers.push(std::thread::spawn(move || {
            for _ in 0..20_000 {
                cc.apply_local(core);
            }
        }));
    }
    for i in 0..2_000u32 {
        c.set_profile(0, (i % 3) as u8);
    }
    for h in workers {
        h.join().unwrap();
    }
    // Final idle on every core converges to the last profile (1999 % 3 == 1 -> 0x80).
    let expected = c.current_epp();
    for core in 0..4 {
        c.apply_local(core);
        assert_eq!(c.applied_epp[core].load(Ordering::Relaxed), expected);
    }
}

#[test]
fn residency_sampling_gates_rdmsr_on_500ms_window() {
    let core = CoreIdleModel::new();
    let mut msrs_read = Vec::new();

    // First 499 ms: zero MSR reads.
    for ms in 0..500u64 {
        assert!(!core.sample_residency(ms, |m| {
            msrs_read.push(m);
            m as u64
        }));
    }
    assert!(msrs_read.is_empty());

    // Exact 500 ms boundary: reads 0x3FC, 0x3FD, 0x3FE once.
    assert!(core.sample_residency(500, |m| {
        msrs_read.push(m);
        (m as u64) * 10
    }));
    assert_eq!(msrs_read, vec![0x3FC, 0x3FD, 0x3FE]);
    assert_eq!(core.residency[0].load(Ordering::Relaxed), 0x3FC * 10);
    assert_eq!(core.residency[1].load(Ordering::Relaxed), 0x3FD * 10);
    assert_eq!(core.residency[2].load(Ordering::Relaxed), 0x3FE * 10);

    // Next 499 ms (including lagging clock 450): zero MSR reads.
    msrs_read.clear();
    assert!(!core.sample_residency(450, |m| {
        msrs_read.push(m);
        0
    }));
    for ms in 501..1000u64 {
        assert!(!core.sample_residency(ms, |m| {
            msrs_read.push(m);
            0
        }));
    }
    assert!(msrs_read.is_empty());

    // 1000 ms boundary: fires again.
    assert!(core.sample_residency(1000, |m| {
        msrs_read.push(m);
        (m as u64) * 20
    }));
    assert_eq!(msrs_read, vec![0x3FC, 0x3FD, 0x3FE]);
    assert_eq!(core.residency[2].load(Ordering::Relaxed), 0x3FE * 20);

    // 10,000 wakeups spanning 2,000 ms (from 1000..3000): at most 4 bursts (12 rdmsr).
    let mut rdmsr_count = 0usize;
    for i in 0..10_000u64 {
        let ms = 1000 + (i * 2000) / 10_000;
        core.sample_residency(ms, |_| {
            rdmsr_count += 1;
            i
        });
    }
    assert!(rdmsr_count <= 12, "expected <= 12 rdmsr, got {rdmsr_count}");
}

#[test]
fn pack_pkg_power_limit_matches_pl1_clamp_and_cpu_cap_bit_for_bit() {
    let bases = [
        0u64,
        0x0018_0000_0018_0000,               // time windows set, cur PL1/PL2 == 0
        0x00DD_8320_00DC_8168,               // typical Intel x17 45W/100W + time windows
        0x00DD_8030_00DC_8020,               // firmware limit lower than 15W/25W (must not raise!)
        0x00FF_FFFF_00FF_FFFF & !(1u64 << 63), // high bits + clamp bits set
    ];
    for unit in 0..=15u64 {
        let raw_unit = unit | (0x0E << 8); // also include energy-unit bits to verify masking
        for &base in &bases {
            assert_eq!(
                pack_pkg_power_limit(base, raw_unit, 15, 25, true),
                reference_pl1_clamp(base, raw_unit),
                "clamp mismatch for unit={unit} base={base:#x}"
            );
            for watts in [1u8, 15, 25, 45, 65, 165, 255] {
                assert_eq!(
                    pack_pkg_power_limit(base, raw_unit, watts as u64, watts as u64, false),
                    reference_cpu_cap(base, raw_unit, watts),
                    "cpu_cap mismatch for unit={unit} base={base:#x} watts={watts}"
                );
            }
        }
    }
}

#[test]
fn hw_rw_macro_expands_cleanly_for_all_widths() {
    #[derive(Clone, Copy)]
    struct FakePci(u32);
    trait FakeHandler {
        fn read_u8(&self, a: usize) -> u8;
        fn write_u8(&self, a: usize, v: u8);
        fn read_u16(&self, a: usize) -> u16;
        fn write_u16(&self, a: usize, v: u16);
        fn read_u32(&self, a: usize) -> u32;
        fn write_u32(&self, a: usize, v: u32);
        fn read_u64(&self, a: usize) -> u64;
        fn write_u64(&self, a: usize, v: u64);
        fn read_io_u8(&self, a: u16) -> u8;
        fn write_io_u8(&self, a: u16, v: u8);
        fn read_io_u16(&self, a: u16) -> u16;
        fn write_io_u16(&self, a: u16, v: u16);
        fn read_io_u32(&self, a: u16) -> u32;
        fn write_io_u32(&self, a: u16, v: u32);
        fn read_pci_u8(&self, a: FakePci, o: u16) -> u8;
        fn write_pci_u8(&self, a: FakePci, o: u16, v: u8);
        fn read_pci_u16(&self, a: FakePci, o: u16) -> u16;
        fn write_pci_u16(&self, a: FakePci, o: u16, v: u16);
        fn read_pci_u32(&self, a: FakePci, o: u16) -> u32;
        fn write_pci_u32(&self, a: FakePci, o: u16, v: u32);
    }
    unsafe fn mmio_read(a: usize, n: u8) -> u64 { (a as u64) + n as u64 }
    unsafe fn mmio_write(_: usize, _: u8, _: u64) {}
    unsafe fn io_read(p: u16, n: u8) -> u64 { (p as u64) + n as u64 }
    unsafe fn io_write(_: u16, _: u8, _: u64) {}
    fn pci_op(a: FakePci, o: u16, n: u8, w: Option<u32>) -> u32 {
        if w.is_some() { 0 } else { a.0 + o as u32 + n as u32 }
    }
    macro_rules! hw_rw {
        ($($r:ident $w:ident $a:ty, $t:ty, $n:expr => $rf:ident $wf:ident;)*) => {$(
            fn $r(&self, a: $a) -> $t { unsafe { $rf(a, $n) as $t } }
            fn $w(&self, a: $a, v: $t) { unsafe { $wf(a, $n, v as u64) } }
        )*};
        (pci $($r:ident $w:ident $t:ty, $n:expr;)*) => {$(
            fn $r(&self, a: FakePci, o: u16) -> $t { pci_op(a, o, $n, None) as $t }
            fn $w(&self, a: FakePci, o: u16, v: $t) { pci_op(a, o, $n, Some(v as u32)); }
        )*};
    }
    struct H;
    impl FakeHandler for H {
        hw_rw!(
            read_u8 write_u8 usize, u8, 1 => mmio_read mmio_write;
            read_u16 write_u16 usize, u16, 2 => mmio_read mmio_write;
            read_u32 write_u32 usize, u32, 4 => mmio_read mmio_write;
            read_u64 write_u64 usize, u64, 8 => mmio_read mmio_write;
            read_io_u8 write_io_u8 u16, u8, 1 => io_read io_write;
            read_io_u16 write_io_u16 u16, u16, 2 => io_read io_write;
            read_io_u32 write_io_u32 u16, u32, 4 => io_read io_write;
        );
        hw_rw!(pci
            read_pci_u8 write_pci_u8 u8, 1;
            read_pci_u16 write_pci_u16 u16, 2;
            read_pci_u32 write_pci_u32 u32, 4;
        );
    }
    let h = H;
    assert_eq!(h.read_u8(10), 11);
    assert_eq!(h.read_u64(10), 18);
    assert_eq!(h.read_io_u32(4), 8);
    assert_eq!(h.read_pci_u16(FakePci(100), 8), 110);
    h.write_u8(1, 2);
    h.write_u16(1, 2);
    h.write_u32(1, 2);
    h.write_u64(1, 2);
    h.write_io_u8(1, 2);
    h.write_io_u16(1, 2);
    h.write_io_u32(1, 2);
    h.write_pci_u8(FakePci(0), 0, 1);
    h.write_pci_u16(FakePci(0), 0, 1);
    h.write_pci_u32(FakePci(0), 0, 1);
    assert_eq!(h.read_u16(10), 12);
    assert_eq!(h.read_u32(10), 14);
    assert_eq!(h.read_io_u8(4), 5);
    assert_eq!(h.read_io_u16(4), 6);
    assert_eq!(h.read_pci_u8(FakePci(100), 8), 109);
    assert_eq!(h.read_pci_u32(FakePci(100), 8), 112);
}

#[test]
fn acpi_source_enforces_hotpath_isolation_compaction_and_anchors() {
    let src = std::fs::read_to_string("kernel/src/hal/acpi.rs").expect("read acpi.rs");

    // 1. Cache-line-aligned per-core idle state, separate from MONITOR_LINES.
    assert!(src.contains("#[repr(align(64))]\nstruct CoreIdle"));
    assert!(src.contains("static CORE_IDLE: [CoreIdle; 64]"));
    assert!(src.contains("static MONITOR_LINES: [Line; 64]"));
    assert!(!src.contains("static PROFILE_APPLIED"));
    assert!(!src.contains("static CORE_RESIDENCY"));

    // 2. Lock-free profile_apply_local (zero LOCK XCHG on steady-state idle).
    let prof = src
        .split("fn profile_apply_local()")
        .nth(1)
        .unwrap()
        .split("fn bump_profile()")
        .next()
        .unwrap();
    assert!(prof.contains("if slot.load(Ordering::Relaxed) == epoch { return; }"));
    assert!(prof.contains("slot.store(epoch, Ordering::Release);"));
    assert!(!prof.contains("slot.swap("), "profile_apply_local must not run LOCK XCHG on idle");

    // 3. 500 ms Tiger Lake residency MSR gating.
    assert!(src.contains("const RESIDENCY_SAMPLE_MS: u64 = 500;"));
    assert!(src.contains("fn sample_residency(&self, now_ms: u64)"));
    assert!(src.contains("state.sample_residency("));

    // 4. Deduplicated sleep state, CF9 reset, PL1/PL2 packing, and table-driven S3 MSRs.
    assert!(src.contains("fn write_sleep_state("));
    assert!(src.contains("fn cf9_reset(val: u8)"));
    assert!(src.contains("fn pack_pkg_power_limit("));
    assert!(src.contains(
        "const S3_MSRS: [u32; 8] = [0x277, 0xC000_0081, 0xC000_0082, 0xC000_0084, 0xC000_0100, 0xC000_0101, 0xC000_0102, 0x1B];"
    ));

    // 5. Preserved critical anchors for no_per_process_tables_gate.sh and views_epoch_s2c.rs.
    let s3 = src
        .split("fn s3_enter_and_resume(")
        .nth(1)
        .unwrap()
        .split("core::arch::global_asm!")
        .next()
        .unwrap();
    assert!(s3.contains("let (saved_frame, saved_cr3_flags) = x86_64::registers::control::Cr3::read_raw();"));
    assert!(s3.contains("Cr4::write(saved_cr4)"));
}
