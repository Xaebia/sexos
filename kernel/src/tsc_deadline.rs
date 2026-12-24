// SPDX-License-Identifier: GPL-3.0-only
//! Tickless `IA32_TSC_DEADLINE` (MSR `0x6E0`) one-shot timer and coalesced wake beats.
//! Pure state machine and overflow-safe math live in `sex_kernel_rules::tsc_deadline_rules`.
use crate::core_local::{CoreLocal, INITIALIZED};
use core::sync::atomic::{AtomicU64, Ordering as O};
pub use sex_kernel_rules::tsc_deadline_rules::*;
use x86_64::instructions::interrupts::without_interrupts;
use x86_64::registers::model_specific::Msr;

static ARMED: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];

fn core_idx() -> usize {
    let c = if INITIALIZED.load(O::Acquire) { Some(CoreLocal::get()) } else { CoreLocal::try_get() };
    c.map_or(0, |c| c.core_id as usize) & 63
}

fn write_msr(val: u64) {
    ARMED[core_idx()].store(val, O::Relaxed);
    unsafe { Msr::new(IA32_TSC_DEADLINE_MSR).write(val); }
}

pub fn rdtsc_ordered() -> u64 {
    unsafe { core::arch::x86_64::_mm_lfence(); core::arch::x86_64::_rdtsc() }
}

pub fn init_caps(has_tsc_deadline: bool, has_invariant_tsc: bool, boot_tsc: u64, tsc_hz: u64) {
    without_interrupts(|| STATE.init_caps(has_tsc_deadline, has_invariant_tsc, boot_tsc, tsc_hz));
}

pub fn ticks_now(now_tsc: u64) -> u64 {
    STATE.ticks_now(now_tsc, crate::interrupts::TICKS.load(O::Relaxed))
}

/// Advances global `TICKS` from monotonic TSC when `IA32_TSC_DEADLINE` is active,
/// preventing waking cores from observing a stale pre-sleep `TICKS` value.
pub fn sync_ticks() -> u64 {
    let cur = crate::interrupts::TICKS.load(O::Relaxed);
    let t = available().then(|| ticks_now(rdtsc_ordered())).unwrap_or(cur);
    if t > cur { crate::interrupts::TICKS.fetch_max(t, O::Relaxed).max(t) } else { cur }
}

pub fn arm_before_idle(next: u64) {
    if !available() { STATE.rw.0[4].fetch_add(1, O::Relaxed); return; }
    without_interrupts(|| write_msr(STATE.plan_arm(rdtsc_ordered(), next).unwrap_or(0)));
}

pub fn disarm() { if available() { arm_before_idle(DISARM_DEADLINE); } }

fn arm_tick(force: bool) {
    without_interrupts(|| {
        if let Some(v) = STATE.arm_tick(&ARMED[core_idx()], rdtsc_ordered(), force) { write_msr(v); }
    });
}
pub fn arm_next_tick() { arm_tick(true); }
/// Re-arms a disarmed core's preemption tick on IPI wake (zero-cost when already armed).
pub fn ensure_tick_armed() { arm_tick(false); }
/// Restores 1 ms preemption tick after tickless idle wake and advances global `TICKS`.
pub fn wake_from_idle(after_us: u32, tick_us: u32) -> u64 { arm_tick(after_us > tick_us); sync_ticks() }

pub fn until_deadline_us(now_tsc: u64) -> u32 {
    STATE.until_deadline_us(now_tsc, ARMED[core_idx()].load(O::Relaxed))
}

pub fn reanchor_after_s3(now_tsc: u64, saved_ticks: u64) {
    without_interrupts(|| {
        STATE.reanchor_after_s3(now_tsc, saved_ticks);
        ARMED.iter().for_each(|s| s.store(0, O::Relaxed));
        crate::interrupts::TICKS.fetch_max(saved_ticks, O::Relaxed);
    });
}
