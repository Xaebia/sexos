// SPDX-License-Identifier: GPL-3.0-only
//! Tickless `IA32_TSC_DEADLINE` (MSR `0x6E0`) one-shot timer and coalesced wake beats.
//! Pure state machine and overflow-safe math live in `sex_kernel_rules::tsc_deadline_rules`.
use core::sync::atomic::{AtomicU64, Ordering as O};
pub use sex_kernel_rules::tsc_deadline_rules::*;
use x86_64::registers::model_specific::Msr;

static ARMED: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];

fn core_idx() -> usize {
    crate::core_local::CoreLocal::try_get().map_or(0, |c| c.core_id as usize) & 63
}

pub fn rdtsc_ordered() -> u64 {
    unsafe { core::arch::x86_64::_mm_lfence(); core::arch::x86_64::_rdtsc() }
}

pub fn ticks_now(now_tsc: u64) -> u64 {
    STATE.ticks_now(now_tsc, crate::interrupts::TICKS.load(O::Relaxed))
}

pub fn arm_before_idle(next_deadline_tsc: u64) {
    if !available() { STATE.0[8].fetch_add(1, O::Relaxed); return; }
    let val = STATE.plan_arm(rdtsc_ordered(), next_deadline_tsc).unwrap_or(0);
    ARMED[core_idx()].store(val, O::Relaxed);
    unsafe { Msr::new(IA32_TSC_DEADLINE_MSR).write(val); }
}

pub fn disarm() { if available() { arm_before_idle(DISARM_DEADLINE); } }

pub fn arm_next_tick() {
    let per = STATE.0[3].load(O::Acquire) / 1_000;
    if per != 0 { arm_before_idle(rdtsc_ordered().saturating_add(per).min(DISARM_DEADLINE - 1)); }
}

pub fn until_deadline_us(now_tsc: u64) -> u32 {
    STATE.until_deadline_us(now_tsc, ARMED[core_idx()].load(O::Relaxed))
}

pub fn reanchor_after_s3(now_tsc: u64, saved_ticks: u64) {
    STATE.reanchor_after_s3(now_tsc, saved_ticks);
    crate::interrupts::TICKS.fetch_max(saved_ticks, O::Relaxed);
}
