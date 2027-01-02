//! Minimal SMP bring-up — Phase 4 scope: PSCI CPU_ON for core 1, AP does
//! EL-handling + MMU-on with the SHARED page tables (single global VAS),
//! prints SEX_ARM_AP_OK, sets AP_DONE, WFEs. No per-AP scheduling yet.
//!
//! Cache-coherence protocol (documented, gate-listed): before CPU_ON the
//! BSP cleans+invalidates D-cache over the whole kernel image (page
//! tables were written with caches OFF so RAM is clean; post-MMU globals
//! like TTBR0_PA are dirty in D-cache and the AP reads them with caches
//! OFF) and invalidates I-cache. AP prints/sets AP_DONE only AFTER its
//! MMU is on (inner-shareable coherent with BSP).

use super::registers::*;
use super::serial;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// AP handshake (post-MMU both sides → coherent).
static AP_DONE: AtomicU64 = AtomicU64::new(0);

/// Guard flag armed ONLY around the single `smc #0` instruction inside
/// `sex_arm_psci_cpu_on_smc`. Cleared unconditionally both in the trap
/// recovery hook and immediately after the call returns, so real EL1
/// synchronous exceptions always remain fail-closed.
static PSCI_PROBE_ACTIVE: AtomicBool = AtomicBool::new(false);

/// AP's own 16 KiB stack.
#[repr(align(16))]
pub struct ApStack(#[allow(dead_code)] [u8; 16384]);
#[unsafe(no_mangle)]
pub static mut AP_STACK: ApStack = ApStack([0; 16384]);

core::arch::global_asm!(
    ".text",
    ".balign 4",
    ".global sex_arm_ap_entry",
    "sex_arm_ap_entry:",
    // Entered via PSCI CPU_ON: x0 = context id (unused), MMU off,
    // DAIF unknown, EL = implementation start EL (QEMU virt: EL2).
    "msr DAIFSet, #0xF",
    "mrs x21, CurrentEL",
    "lsr x21, x21, #2",
    "cmp x21, #2",
    "b.eq .Lap_el2",
    "b .Lap_el1",
    ".Lap_el2:",
    "mov x9, #3",
    "msr CNTHCTL_EL2, x9", // EL1 may use CNTP (parity with BSP entry)
    "mov x9, #(1 << 31)",  // HCR_EL2.RW
    "msr HCR_EL2, x9",
    "ldr x9, =0x30D00800", // SCTLR_EL1 safe (mirrors registers.rs)
    "msr SCTLR_EL1, x9",
    "msr CPACR_EL1, xzr",
    "mov x9, #0x3C5",      // EL1h, DAIF masked
    "msr SPSR_EL2, x9",
    "ldr x9, =.Lap_el1",
    "msr ELR_EL2, x9",
    "ldr x9, =AP_STACK",
    "add x9, x9, #16384",
    "msr SP_EL1, x9",
    "eret",
    ".Lap_el1:",
    "ldr x9, =AP_STACK",
    "add x9, x9, #16384",
    "mov sp, x9",
    "bl sex_arm_ap_main",
    ".Lap_halt:",
    "wfe",
    "b .Lap_halt",

    // Dedicated AAPCS64/SMCCC wrapper for PSCI CPU_ON via SMC.
    // Exposes the exact PC of `smc #0` as `sex_arm_psci_smc_insn` so
    // `el1_sync_boot` can recognize an undefined-SMC trap (e.g. macOS HVF
    // with no EL3/SMC conduit) without ever swallowing arbitrary faults.
    ".balign 4",
    ".global sex_arm_psci_cpu_on_smc",
    ".type sex_arm_psci_cpu_on_smc, %function",
    "sex_arm_psci_cpu_on_smc:",
    ".global sex_arm_psci_smc_insn",
    "sex_arm_psci_smc_insn:",
    "smc #0",
    "ret",
    ".size sex_arm_psci_cpu_on_smc, . - sex_arm_psci_cpu_on_smc",
);

unsafe extern "C" {
    fn sex_arm_ap_entry() -> !;
    fn sex_arm_psci_cpu_on_smc(func_id: u64, mpidr: u64, entry: u64, ctx: u64) -> i64;
    static sex_arm_psci_smc_insn: u8;
    static __kernel_start: u8;
    static __kernel_end: u8;
}

/// AP Rust entry (MMU still OFF here): enable MMU with the shared tables,
/// install VBAR, tag core id, signal, halt.
#[unsafe(no_mangle)]
extern "C" fn sex_arm_ap_main() -> ! {
    unsafe {
        let b0 = super::mmu::ttbr0_pa();
        let b1 = super::mmu::ttbr1_pa();
        dsb_sy();
        core::arch::asm!(
            "msr MAIR_EL1, {m}",
            "msr TCR_EL1, {t}",
            "msr TTBR0_EL1, {b0}",
            "msr TTBR1_EL1, {b1}",
            "isb",
            "msr SCTLR_EL1, {s}",
            "isb",
            m = in(reg) MAIR_EL1_V,
            t = in(reg) TCR_EL1_V,
            b0 = in(reg) b0,
            b1 = in(reg) b1,
            s = in(reg) SCTLR_EL1_MMU,
            options(nostack),
        );
        super::exceptions::init(); // VBAR (shared vectors)
        core::arch::asm!("msr TPIDR_EL1, {}", in(reg) 1u64, options(nostack));
        serial::write_str("SEX_ARM_AP_OK\n");
        AP_DONE.store(1, Ordering::Release);
        loop { wfe() }
    }
}

/// Narrow EL1-boot synchronous-fault recovery hook for the guarded PSCI
/// `smc #0` probe. Returns `true` ONLY when:
///   1. `PSCI_PROBE_ACTIVE` is armed (strictly bracketing the SMC call),
///   2. `ESR_EL1.EC == 0x00` (`EC_UNKNOWN` — undefined SMC at EL1 without EL3),
///   3. `ELR_EL1` equals the exact address of `sex_arm_psci_smc_insn`.
/// On match, immediately disarms `PSCI_PROBE_ACTIVE`, writes
/// `PSCI_RET_NOT_SUPPORTED` (`-1`) into saved `x0`, and advances saved
/// `ELR_EL1` by 4 bytes past `smc #0` (to `ret`), preserving all other
/// registers and `SPSR_EL1`.
///
/// SAFETY: `frame` must point to a valid 272-byte EL1 exception frame saved
/// by `sex_arm_el1_sync`.
pub unsafe fn try_recover_psci_smc_fault(esr: u64, elr: u64, frame: u64) -> bool {
    if !PSCI_PROBE_ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    let ec = (esr >> 26) & 0x3F;
    let smc_pc = &raw const sex_arm_psci_smc_insn as u64;
    if ec != EC_UNKNOWN || elr != smc_pc {
        return false;
    }
    PSCI_PROBE_ACTIVE.store(false, Ordering::Release);
    unsafe {
        let f = frame as *mut u64;
        f.add(0).write_volatile(PSCI_RET_NOT_SUPPORTED as u64);
        f.add(super::context::OFF_ELR / 8)
            .write_volatile(elr.wrapping_add(4));
    }
    true
}

/// BSP side: clean caches, CPU_ON core 1, wait for the AP marker flag.
/// Under accelerators without an SMC/PSCI conduit (e.g. macOS HVF), the
/// guarded SMC probe recovers cleanly, emits `ap_boot=skip_no_psci` and
/// `ap_ack=0`, and returns so Phases 4-6 continue single-core without
/// claiming AP bring-up.
pub fn boot_ap() {
    unsafe {
        // Clean D-cache to PoC over the kernel image (AP reads with
        // caches off), then I-cache, then DSB+ISB.
        let start = &raw const __kernel_start as u64;
        let end = &raw const __kernel_end as u64;
        let mut p = start & !0x3F;
        while p < end {
            core::arch::asm!("dc cvac, {}", in(reg) p, options(nostack));
            p += 64;
        }
        core::arch::asm!("dsb sy", "ic iallu", "dsb sy", "isb", options(nostack));
        let entry = sex_arm_ap_entry as *const () as u64; // physical == link address
        // PSCI conduit: QEMU TCG implements PSCI via SMC (intercepted in
        // QEMU's CPU loop); HVC from EL1 traps to the GUEST's EL2 where no
        // vectors exist — runtime-found 2026-07-22 (HVC never returned,
        // BSP spun at VBAR_EL2=0). SMC matches QEMU virt's DTB-advertised
        // psci method under TCG. Under macOS HVF (EL1-only, no SMC conduit),
        // `smc #0` traps with EC=0x00 at `sex_arm_psci_smc_insn` and the
        // guarded hook returns `PSCI_RET_NOT_SUPPORTED`.
        PSCI_PROBE_ACTIVE.store(true, Ordering::Release);
        core::arch::asm!("dsb sy", "isb", options(nostack));
        let ret = sex_arm_psci_cpu_on_smc(PSCI_CPU_ON, AP_MPIDR, entry, 0);
        PSCI_PROBE_ACTIVE.store(false, Ordering::Release);
        if ret == PSCI_RET_NOT_SUPPORTED {
            serial::write_str("[sex.arm.smp] ap_boot=skip_no_psci\n");
            serial::write_str("[sex.arm.smp] ap_ack=0\n");
            return;
        }
        if ret != 0 {
            serial::write_str("[sex.arm.smp] FATAL psci_ret=");
            serial::write_dec(ret as u64);
            serial::write_str("\nSEX_ARM_PHASE4_FAIL\n");
            loop { core::hint::spin_loop() }
        }
        serial::write_str("[sex.arm.smp] ap_boot=1\n");
        let mut spins: u64 = 0;
        while AP_DONE.load(Ordering::Acquire) == 0 {
            spins += 1;
            if spins > 100_000_000 {
                serial::write_str("[sex.arm.smp] FATAL ap_timeout\nSEX_ARM_PHASE4_FAIL\n");
                loop { core::hint::spin_loop() }
            }
            core::hint::spin_loop();
        }
        serial::write_str("[sex.arm.smp] ap_ack=1\n");
    }
}
