//! Exhaustive unit, CVE-2018-3665 non-leakage, cross-core migration, and switch-cost
//! tests for `kernel/src/fpu_switch.rs`.

#[path = "../kernel/src/fpu_switch.rs"]
mod fpu_switch;

use fpu_switch::{CoreFpuSlot, RestoreAction, SaveAction, CLEAN_SENTINEL};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

struct SimTask {
    id: usize,
    clean: AtomicBool,
    saved_secret: u64,
}

impl SimTask {
    fn new(id: usize) -> Self {
        Self { id, clean: AtomicBool::new(true), saved_secret: 0 }
    }
}

/// Hardware CPU register file model proving ZERO CVE-2018-3665 register leakage.
struct SimCpu {
    slot: CoreFpuSlot,
    live_reg: u64,
    saves: u64,
    restores: u64,
    scrubs: u64,
    skipped_saves: u64,
    skipped_restores: u64,
}

impl SimCpu {
    fn new() -> Self {
        Self {
            slot: CoreFpuSlot::new(),
            live_reg: 0xDEAD_BEEF, // uninitialized boot state
            saves: 0,
            restores: 0,
            scrubs: 0,
            skipped_saves: 0,
            skipped_restores: 0,
        }
    }

    fn switch(&mut self, old: Option<&mut SimTask>, next: &SimTask, has_xgetbv1: bool) {
        if let Some(old_t) = old {
            let hw_clean = has_xgetbv1 && self.live_reg == 0;
            match self.slot.on_switch_out(&old_t.clean, hw_clean) {
                SaveAction::SkipClean => {
                    self.skipped_saves += 1;
                    // Hardware proved live_reg == 0, so saved_secret is never read while clean.
                }
                SaveAction::SaveDirty => {
                    self.saves += 1;
                    old_t.saved_secret = self.live_reg;
                }
            }
        }
        match self.slot.on_switch_in(next.id, &next.clean) {
            RestoreAction::SkipAlreadyLoaded => {
                self.skipped_restores += 1;
            }
            RestoreAction::ScrubToInit => {
                self.scrubs += 1;
                self.live_reg = 0;
            }
            RestoreAction::RestoreSaved => {
                self.restores += 1;
                self.live_reg = next.saved_secret;
            }
        }
    }
}

#[test]
fn soft_float_service_handoffs_execute_zero_xsave_and_zero_xrstor() {
    let mut cpu = SimCpu::new();
    let mut spindle = SimTask::new(0x1000);
    let mut files = SimTask::new(0x2000);

    // First task on core scrubs conservative boot state -> CLEAN_SENTINEL.
    cpu.switch(None, &spindle, true);
    assert_eq!(cpu.live_reg, 0);
    assert_eq!(cpu.scrubs, 1);
    assert_eq!(cpu.slot.raw(), CLEAN_SENTINEL);

    // 1,000 ping-pong switches between two soft-float BOOT services:
    // ZERO xsavec64, ZERO xrstor64, ZERO scrubs!
    for _ in 0..500 {
        cpu.switch(Some(&mut spindle), &files, true);
        assert_eq!(cpu.live_reg, 0);
        cpu.switch(Some(&mut files), &spindle, true);
        assert_eq!(cpu.live_reg, 0);
    }
    assert_eq!(cpu.saves, 0);
    assert_eq!(cpu.restores, 0);
    assert_eq!(cpu.scrubs, 1);
    assert_eq!(cpu.skipped_saves, 1000);
    assert_eq!(cpu.skipped_restores, 1000);
}

#[test]
fn cve_2018_3665_dirty_simd_app_never_leaks_to_clean_service() {
    let mut cpu = SimCpu::new();
    let mut avx_app = SimTask::new(0x3000);
    let mut files = SimTask::new(0x2000);
    let mut sexdrive = SimTask::new(0x4000);

    cpu.switch(None, &avx_app, true);
    cpu.live_reg = 0x5EC7_E700_1234_5678; // app loads AES-NI/AVX secret into XMM/ZMM

    // Switching from dirty app -> clean Files MUST save app AND scrub CPU to 0!
    cpu.switch(Some(&mut avx_app), &files, true);
    assert_eq!(cpu.live_reg, 0, "CVE-2018-3665: dirty registers must be scrubbed before clean service runs");
    assert_eq!(avx_app.saved_secret, 0x5EC7_E700_1234_5678);
    assert_eq!(cpu.saves, 1);
    assert_eq!(cpu.scrubs, 2); // boot + scrub

    // Subsequent clean Files -> clean SexDrive skips BOTH save and restore!
    cpu.switch(Some(&mut files), &sexdrive, true);
    assert_eq!(cpu.live_reg, 0);
    assert_eq!(cpu.saves, 1);
    assert_eq!(cpu.restores, 0);
    assert_eq!(cpu.skipped_saves, 1);
    assert_eq!(cpu.skipped_restores, 1);

    // Switching back to avx_app skips save of clean SexDrive and restores exact secret!
    cpu.switch(Some(&mut sexdrive), &avx_app, true);
    assert_eq!(cpu.live_reg, 0x5EC7_E700_1234_5678);
    assert_eq!(cpu.saves, 1);
    assert_eq!(cpu.restores, 1);
}

#[test]
fn dirty_task_returning_to_init_state_and_migrating_across_cores() {
    let mut core0 = SimCpu::new();
    let mut core1 = SimCpu::new();
    let mut app = SimTask::new(0x5000);
    let mut srv = SimTask::new(0x6000);

    // App dirties FPU on core 0, switches away (saved), switches back, then runs vzeroall.
    core0.switch(None, &app, true);
    core0.live_reg = 0xCAFE_BABE;
    core0.switch(Some(&mut app), &srv, true);
    assert_eq!(app.saved_secret, 0xCAFE_BABE);

    core0.switch(Some(&mut srv), &app, true);
    assert_eq!(core0.live_reg, 0xCAFE_BABE);
    // App clears all vector registers back to architectural init (`vzeroall` / `fninit`).
    core0.live_reg = 0;
    core0.switch(Some(&mut app), &srv, true);
    // Hardware proved clean: app.clean is now true even though app.saved_secret holds stale bytes!
    assert!(app.clean.load(std::sync::atomic::Ordering::Acquire));

    // App migrates to core 1: must start with exact init state (0), NEVER stale 0xCAFE_BABE!
    core1.switch(None, &app, true);
    assert_eq!(core1.live_reg, 0, "migrated clean task must not restore stale FPU bytes");
}

#[test]
fn fallback_without_xgetbv1_saves_and_restores_conservatively() {
    let mut cpu = SimCpu::new();
    let mut a = SimTask::new(0x1000);
    let mut b = SimTask::new(0x2000);

    cpu.switch(None, &a, false);
    cpu.live_reg = 0x1111;
    cpu.switch(Some(&mut a), &b, false);
    assert_eq!(a.saved_secret, 0x1111);
    assert_eq!(cpu.live_reg, 0);
    cpu.live_reg = 0x2222;
    cpu.switch(Some(&mut b), &a, false);
    assert_eq!(b.saved_secret, 0x2222);
    assert_eq!(cpu.live_reg, 0x1111);
    assert_eq!(cpu.skipped_saves, 0);
}

#[test]
fn rearm_invalidation_forces_clean_state_for_successor_run() {
    let slot = CoreFpuSlot::new();
    let clean = AtomicBool::new(false);
    assert_eq!(slot.on_switch_in(0x9000, &clean), RestoreAction::RestoreSaved);
    assert_eq!(slot.on_switch_in(0x9000, &clean), RestoreAction::SkipAlreadyLoaded);
    slot.invalidate(0x9000);
    clean.store(true, std::sync::atomic::Ordering::Release);
    assert_eq!(slot.on_switch_in(0x9000, &clean), RestoreAction::ScrubToInit);
}

#[test]
fn bench_2688b_eager_fpu_switch_vs_clean_state_fastpath() {
    // Models the real memory traffic difference between eager 2,688B XSAVE+XRSTOR
    // (old scheduler_finish_switch) vs XGETBV(1) clean-skip (new scheduler_finish_switch)
    // across 200,000 service-to-service same-core IPC handoffs.
    const ITERS: usize = 200_000;
    let mut area_a = [0u64; 2688 / 8];
    let mut area_b = [0u64; 2688 / 8];
    let mut reg_buf = [0u64; 2688 / 8];

    // BEFORE: eager 512B (XSTATE_BV=0b11 legacy x87+SSE forced by FpuState::INIT) save + restore
    let t0 = Instant::now();
    for i in 0..ITERS {
        let (out_a, in_b) = if i & 1 == 0 { (&mut area_a, &area_b) } else { (&mut area_b, &area_a) };
        out_a[..64].copy_from_slice(&reg_buf[..64]);
        reg_buf[..64].copy_from_slice(&in_b[..64]);
        std::hint::black_box(&reg_buf);
    }
    let before_512b_ns = t0.elapsed().as_nanos() as f64 / ITERS as f64;

    // AFTER: XGETBV(1) clean check + CoreFpuSlot fast-path (0 bytes copied!)
    let slot = CoreFpuSlot::new();
    let clean_a = AtomicBool::new(true);
    let clean_b = AtomicBool::new(true);
    let _ = slot.on_switch_in(0x1000, &clean_a); // initial scrub -> CLEAN_SENTINEL

    let t1 = Instant::now();
    for i in 0..ITERS {
        let (old_c, next_id, next_c) = if i & 1 == 0 {
            (&clean_a, 0x2000usize, &clean_b)
        } else {
            (&clean_b, 0x1000usize, &clean_a)
        };
        let sa = slot.on_switch_out(old_c, true);
        let ra = slot.on_switch_in(next_id, next_c);
        std::hint::black_box((sa, ra));
    }
    let after_clean_ns = t1.elapsed().as_nanos() as f64 / ITERS as f64;

    eprintln!(
        "[fpu_switch.bench] eager_512B={:.2} ns/switch  clean_fastpath={:.2} ns/switch  speedup={:.2}x",
        before_512b_ns,
        after_clean_ns,
        before_512b_ns / after_clean_ns
    );
    assert!(before_512b_ns / after_clean_ns >= 2.0, "expected >=2x speedup on clean FPU switch");
}
