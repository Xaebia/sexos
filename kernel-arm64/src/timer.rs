//! ARM Generic Timer (CNTP, non-secure physical, PPI 30; honest CNTV PPI 27
//! fallback when CNTP traps under EL1-only hypervisors like macOS HVF) — Phase 4.
//! Programs a periodic tick by reloading TVAL each interrupt.

use super::registers::*;
use super::serial;
use core::sync::atomic::{AtomicBool, Ordering};

static mut FREQ: u64 = 0;

/// Set to `true` only when the guarded `CNTP_TVAL_EL0` probe traps with
/// `EC == 0x00` (e.g. macOS HVF where `CNTHCTL_EL2.EL1PCEN == 0` and only
/// the virtual timer `CNTV_*_EL0` on PPI 27 is exposed to EL1 guests).
static USE_VTIMER: AtomicBool = AtomicBool::new(false);

/// Guard flag armed strictly around the single `msr CNTP_TVAL_EL0` probe
/// instruction inside `sex_arm_cntp_write_tval`.
static CNTP_PROBE_ACTIVE: AtomicBool = AtomicBool::new(false);

core::arch::global_asm!(
    ".text",
    ".balign 4",
    ".global sex_arm_cntp_write_tval",
    ".type sex_arm_cntp_write_tval, %function",
    "sex_arm_cntp_write_tval:",
    // x0 = tval; returns x0 = 0 if CNTP_TVAL_EL0 succeeded, or 1 if the
    // guarded probe trapped with EC=0x00.
    "mov x1, x0",
    "mov x0, xzr",
    ".global sex_arm_cntp_probe_insn",
    "sex_arm_cntp_probe_insn:",
    "msr CNTP_TVAL_EL0, x1",
    "ret",
    ".size sex_arm_cntp_write_tval, . - sex_arm_cntp_write_tval",
);

unsafe extern "C" {
    fn sex_arm_cntp_write_tval(tval: u64) -> u64;
    static sex_arm_cntp_probe_insn: u8;
}

/// Narrow EL1-boot synchronous-fault recovery hook for the guarded
/// `CNTP_TVAL_EL0` probe. Returns `true` ONLY when `CNTP_PROBE_ACTIVE` is
/// armed, `ESR_EL1.EC == 0x00`, and `ELR_EL1` equals the exact PC of
/// `sex_arm_cntp_probe_insn`. Disarms immediately, writes `1` to saved `x0`,
/// and advances saved `ELR_EL1` by 4 bytes (to `ret`).
///
/// SAFETY: `frame` must point to a valid 272-byte EL1 exception frame saved
/// by `sex_arm_el1_sync`.
pub unsafe fn try_recover_cntp_fault(esr: u64, elr: u64, frame: u64) -> bool {
    if !CNTP_PROBE_ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    let ec = (esr >> 26) & 0x3F;
    let probe_pc = &raw const sex_arm_cntp_probe_insn as u64;
    if ec != EC_UNKNOWN || elr != probe_pc {
        return false;
    }
    CNTP_PROBE_ACTIVE.store(false, Ordering::Release);
    unsafe {
        let f = frame as *mut u64;
        f.add(0).write_volatile(1);
        f.add(super::context::OFF_ELR / 8)
            .write_volatile(elr.wrapping_add(4));
    }
    true
}

/// Expected timer PPI for the active timer source (30 for CNTP, 27 for CNTV).
#[inline]
pub fn expected_intid() -> u32 {
    if USE_VTIMER.load(Ordering::Acquire) {
        INTID_VTIMER
    } else {
        INTID_TIMER
    }
}

/// Read CNTFRQ, program the first tick. GIC PPI 30 must already be
/// enabled (gicv3::init_bsp). Falls back cleanly to CNTV (PPI 27) if
/// CNTP_TVAL_EL0 traps under an EL1-only hypervisor.
pub fn init() {
    let f: u64;
    unsafe { core::arch::asm!("mrs {}, CNTFRQ_EL0", out(reg) f, options(nomem, nostack)) }
    if f == 0 {
        serial::write_str("[sex.arm.timer] FATAL freq=0\n");
        loop { core::hint::spin_loop() }
    }
    unsafe { FREQ = f }
    serial::write_str("[sex.arm.timer] freq=");
    serial::write_dec(f);
    serial::write_str(" hz=");
    serial::write_dec(TIMER_HZ);
    serial::write_str("\n");

    let tval = f / TIMER_HZ;
    CNTP_PROBE_ACTIVE.store(true, Ordering::Release);
    unsafe { core::arch::asm!("dsb sy", "isb", options(nostack)) };
    let trapped = unsafe { sex_arm_cntp_write_tval(tval) };
    CNTP_PROBE_ACTIVE.store(false, Ordering::Release);

    if trapped == 0 {
        // CNTP works (QEMU TCG / KVM / real hardware): ENABLE=1, IMASK=0.
        unsafe { core::arch::asm!("msr CNTP_CTL_EL0, {}", in(reg) 1u64, options(nostack)) }
    } else {
        // CNTP trapped (e.g. macOS HVF): switch cleanly to virtual timer CNTV (PPI 27).
        USE_VTIMER.store(true, Ordering::Release);
        super::gicv3::enable_vtimer_ppi();
        serial::write_str("[sex.arm.timer] fallback=cntv ppi=27\n");
        reload();
        unsafe { core::arch::asm!("msr CNTV_CTL_EL0, {}", in(reg) 1u64, options(nostack)) }
    }
}

/// Reload the countdown for the next tick (call from the IRQ path).
pub fn reload() {
    let tval = unsafe { FREQ } / TIMER_HZ;
    if USE_VTIMER.load(Ordering::Acquire) {
        unsafe { core::arch::asm!("msr CNTV_TVAL_EL0, {}", in(reg) tval, options(nostack)) }
    } else {
        unsafe { core::arch::asm!("msr CNTP_TVAL_EL0, {}", in(reg) tval, options(nostack)) }
    }
}

/// Disable the timer (Phase 5+: the SVC test and later phases run
/// uninterruptible; scheduling resumes only with a real scheduler port).
pub fn disable() {
    if USE_VTIMER.load(Ordering::Acquire) {
        unsafe { core::arch::asm!("msr CNTV_CTL_EL0, {}", in(reg) 0u64, options(nostack)) }
    } else {
        unsafe { core::arch::asm!("msr CNTP_CTL_EL0, {}", in(reg) 0u64, options(nostack)) }
    }
    serial::write_str("[sex.arm.timer] off=1\n");
}
