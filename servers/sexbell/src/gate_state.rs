// SPDX-License-Identifier: GPL-3.0-only
//! Production PKU call gate (`SYS_GATE` syscall 111, export 3): lock-free
//! read-only Bell mixer state (`sound_mixer::STATE`) and notification
//! generation (`BELL_GENERATION`) served directly from SexBell's atomic
//! snapshots without entering the kernel.
//!
//! Safety invariants enforced by `kernel/src/gate.rs`:
//! - [`bell_state_entry`] runs under SexBell's PKU keys on the caller's
//!   per-task gate stack.
//! - It MUST NEVER invoke any syscall (syscalls return `IN_GATE`), take a
//!   blocking lock, allocate, touch MMIO, use FP/SIMD, log, or panic.
//! - Only lock-free `AtomicU64::load(Ordering::Acquire)` reads and pure
//!   integer bit checks are performed.

use core::sync::atomic::{AtomicU64, Ordering};

/// SexBell export number for production mixer/generation state (1 = PING, 2 = BLOCK_META).
pub const EXPORT_BELL_STATE: u64 = 3;

/// Selector for `sex_pdx::sound_mixer::state_with_mic(...)` snapshot word.
pub const QUERY_MIXER_STATE: u64 = 1;
/// Selector for SexBell's monotonic `BELL_GENERATION` counter.
pub const QUERY_BELL_GENERATION: u64 = 2;

/// Mirrors `sex_pdx::sound_mixer::TAG` (high byte `0x4D`, disjoint from gate sentinels).
pub const MIXER_TAG: u64 = 0x4D << 56;
/// Mirrors `sex_pdx::sound_mixer::REFUSED`.
pub const MIXER_REFUSED: u64 = MIXER_TAG | (1 << 55);

/// Mirrors `sex_pdx::gate::UNAVAILABLE`..=`DENIED` error sentinels.
pub const GATE_UNAVAILABLE: u64 = 0xFFFF_FFFF_FFFF_FFE0;
pub const GATE_IN_GATE: u64 = 0xFFFF_FFFF_FFFF_FFE1;
pub const GATE_PEER_DIED: u64 = 0xFFFF_FFFF_FFFF_FFE2;
pub const GATE_DENIED: u64 = u64::MAX;

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
const _: () = {
    assert!(EXPORT_BELL_STATE == sex_pdx::gate::EXPORT_BELL_STATE);
    assert!(EXPORT_BELL_STATE >= 2 && EXPORT_BELL_STATE <= 255);
    assert!(EXPORT_BELL_STATE != sex_pdx::gate::EXPORT_PING);
    assert!(EXPORT_BELL_STATE != sex_pdx::gate::EXPORT_BLOCK_META);
    assert!(EXPORT_BELL_STATE != sex_pdx::gate::EXPORT_NET_WIFI_STATE);
    assert!(MIXER_TAG == sex_pdx::sound_mixer::TAG);
    assert!(MIXER_REFUSED == sex_pdx::sound_mixer::REFUSED);
    assert!(GATE_UNAVAILABLE == sex_pdx::gate::UNAVAILABLE);
    assert!(GATE_IN_GATE == sex_pdx::gate::IN_GATE);
    assert!(GATE_PEER_DIED == sex_pdx::gate::PEER_DIED);
    assert!(GATE_DENIED == sex_pdx::gate::DENIED);
    // Sound mixer words always carry top byte 0x4D, strictly below gate sentinels.
    assert!((MIXER_TAG | ((1u64 << 56) - 1)) < GATE_UNAVAILABLE);
};

/// True if `value` lies in the reserved `SYS_GATE` sentinel range
/// (`UNAVAILABLE..=DENIED`), which callers must treat as fallback-to-IPC.
#[inline(always)]
pub const fn is_gate_sentinel(value: u64) -> bool {
    value >= GATE_UNAVAILABLE
}

/// Packs the exact `sex_pdx::sound_mixer::state_with_mic` reply word.
#[inline(always)]
#[allow(dead_code)]
pub const fn pack_mixer_state(
    volume: u8,
    muted: bool,
    card: bool,
    mic_volume: u8,
    mic_muted: bool,
) -> u64 {
    let mic = if mic_volume > 100 { 100 } else { mic_volume };
    let atten = 100u8 - mic;
    MIXER_TAG
        | (volume as u64)
        | ((muted as u64) << 8)
        | ((card as u64) << 9)
        | ((atten as u64) << 16)
        | ((mic_muted as u64) << 24)
}

/// 0 while SexBell has not yet finished `sound::init()`; 1 once valid mixer state is published.
static MIXER_READY: AtomicU64 = AtomicU64::new(0);
/// Published `sound_mixer::state_with_mic` word.
static MIXER_STATE: AtomicU64 = AtomicU64::new(0);
/// 0 while SexBell has not yet published initial `BELL_GENERATION`; 1 once published.
static GEN_READY: AtomicU64 = AtomicU64::new(0);
/// Published monotonic `BELL_GENERATION` counter.
static BELL_GEN: AtomicU64 = AtomicU64::new(0);

/// Publishes the latest `sound_mixer::STATE` reply word for lock-free gate reads.
///
/// Called on SexBell's main task once `sound::init()` finishes, on USB audio
/// attach/detach transitions, and after every `mixer_request` state mutation.
/// Skips redundant stores when unchanged to avoid cache-line invalidation.
pub fn publish_mixer_state(word: u64) {
    if MIXER_READY.load(Ordering::Relaxed) == 0 || MIXER_STATE.load(Ordering::Relaxed) != word {
        MIXER_STATE.store(word, Ordering::Release);
        MIXER_READY.store(1, Ordering::Release);
    }
}

/// Publishes the latest monotonic `BELL_GENERATION` counter for lock-free gate reads.
///
/// Called on SexBell's main task before exporting the gate and inside `bump_generation()`.
pub fn publish_generation(generation: u64) {
    BELL_GEN.store(generation, Ordering::Release);
    GEN_READY.store(1, Ordering::Release);
}

#[cfg(test)]
#[allow(dead_code)]
pub fn reset_for_test() {
    MIXER_READY.store(0, Ordering::Release);
    MIXER_STATE.store(0, Ordering::Release);
    GEN_READY.store(0, Ordering::Release);
    BELL_GEN.store(0, Ordering::Release);
}

/// Exported PKU gate entry (`SYS_GATE` syscall 111, export 3).
///
/// Pure lock-free atomic read path: zero syscalls, zero locks, zero allocations,
/// zero MMIO, zero FP/SIMD, zero logging, zero panics. Returns `GATE_UNAVAILABLE`
/// when uninitialized, on unexpected arguments/opcodes, or on sentinel collision.
pub extern "C" fn bell_state_entry(op: u64, b: u64, c: u64, d: u64) -> u64 {
    if (b | c | d) != 0 {
        return GATE_UNAVAILABLE;
    }
    let val = match op {
        QUERY_MIXER_STATE => {
            if MIXER_READY.load(Ordering::Acquire) == 0 {
                return GATE_UNAVAILABLE;
            }
            MIXER_STATE.load(Ordering::Acquire)
        }
        QUERY_BELL_GENERATION => {
            if GEN_READY.load(Ordering::Acquire) == 0 {
                return GATE_UNAVAILABLE;
            }
            BELL_GEN.load(Ordering::Acquire)
        }
        _ => return GATE_UNAVAILABLE,
    };
    if is_gate_sentinel(val) {
        return GATE_UNAVAILABLE;
    }
    val
}

/// Registers [`bell_state_entry`] under [`EXPORT_BELL_STATE`] for trusted
/// services holding a route to SexBell (`SLOT_BELL`).
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
pub fn export() {
    let r = sex_pdx::gate::create(bell_state_entry, EXPORT_BELL_STATE);
    sex_pdx::serial_record!(
        "[sexbell.gate.export] name=bell_state export={} ok={} status={:#x}",
        EXPORT_BELL_STATE,
        r.is_ok() as u8,
        r.err().unwrap_or(0)
    );
}
