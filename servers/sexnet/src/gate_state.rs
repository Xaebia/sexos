// SPDX-License-Identifier: GPL-3.0-only
//! Production PKU call gate (`SYS_GATE` syscall 111, export 4): lock-free
//! read-only Wi-Fi state (`wifi_status::STATE`) served directly from SexNet's
//! atomic snapshot without entering the kernel.
//!
//! Safety invariants enforced by `kernel/src/gate.rs`:
//! - [`net_state_entry`] runs under SexNet's PKU keys on the caller's
//!   per-task gate stack.
//! - It MUST NEVER invoke any syscall (syscalls return `IN_GATE`), take a
//!   blocking lock, allocate, touch MMIO, use FP/SIMD, log, or panic.
//! - Only lock-free `AtomicU64::load(Ordering::Acquire)` reads and pure
//!   integer bit checks are performed.

use core::sync::atomic::{AtomicU64, Ordering};

/// SexNet export number for production Wi-Fi state (1 = PING, 2 = BLOCK_META, 3 = BELL_STATE).
pub const EXPORT_NET_WIFI_STATE: u64 = 4;

/// Selector for `sex_pdx::wifi_status::State::word()` snapshot.
pub const QUERY_WIFI_STATE: u64 = 1;

/// Mirrors `sex_pdx::wifi_status::TAG` (high byte `0x57`, disjoint from gate sentinels).
pub const WIFI_TAG: u64 = 0x57 << 56;

/// Mirrors `sex_pdx::gate::UNAVAILABLE`..=`DENIED` error sentinels.
pub const GATE_UNAVAILABLE: u64 = 0xFFFF_FFFF_FFFF_FFE0;
pub const GATE_IN_GATE: u64 = 0xFFFF_FFFF_FFFF_FFE1;
pub const GATE_PEER_DIED: u64 = 0xFFFF_FFFF_FFFF_FFE2;
pub const GATE_DENIED: u64 = u64::MAX;

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
const _: () = {
    assert!(EXPORT_NET_WIFI_STATE == sex_pdx::gate::EXPORT_NET_WIFI_STATE);
    assert!(EXPORT_NET_WIFI_STATE >= 2 && EXPORT_NET_WIFI_STATE <= 255);
    assert!(EXPORT_NET_WIFI_STATE != sex_pdx::gate::EXPORT_PING);
    assert!(EXPORT_NET_WIFI_STATE != sex_pdx::gate::EXPORT_BLOCK_META);
    assert!(EXPORT_NET_WIFI_STATE != sex_pdx::gate::EXPORT_BELL_STATE);
    assert!(WIFI_TAG == sex_pdx::wifi_status::TAG);
    assert!(GATE_UNAVAILABLE == sex_pdx::gate::UNAVAILABLE);
    assert!(GATE_IN_GATE == sex_pdx::gate::IN_GATE);
    assert!(GATE_PEER_DIED == sex_pdx::gate::PEER_DIED);
    assert!(GATE_DENIED == sex_pdx::gate::DENIED);
    // Wi-Fi state words always carry top byte 0x57, strictly below gate sentinels.
    assert!((WIFI_TAG | ((1u64 << 56) - 1)) < GATE_UNAVAILABLE);
};

/// True if `value` lies in the reserved `SYS_GATE` sentinel range
/// (`UNAVAILABLE..=DENIED`), which callers must treat as fallback-to-IPC.
#[inline(always)]
pub const fn is_gate_sentinel(value: u64) -> bool {
    value >= GATE_UNAVAILABLE
}

/// Packs the exact `sex_pdx::wifi_status::State::word` layout.
#[inline(always)]
#[allow(dead_code)]
pub const fn pack_wifi_state(phase: u8, networks: u8, scans: u16, channels: u8) -> u64 {
    WIFI_TAG
        | (phase as u64)
        | ((networks as u64) << 8)
        | ((scans as u64) << 16)
        | ((channels as u64) << 32)
}

/// 0 while SexNet has not yet published initial Wi-Fi state; 1 once published.
static WIFI_READY: AtomicU64 = AtomicU64::new(0);
/// Published `wifi_status::State::word()`.
static WIFI_STATE: AtomicU64 = AtomicU64::new(0);

/// Publishes the latest `wifi_status::STATE` reply word for lock-free gate reads.
///
/// Called on SexNet's main task after `Wifi::open()`, after every `advance()` step,
/// on link drop in `link_receive()`, and after mutating `wifi::request()` actions.
/// Skips redundant stores when unchanged to avoid cache-line invalidation.
pub fn publish_wifi_state(word: u64) {
    if WIFI_READY.load(Ordering::Relaxed) == 0 || WIFI_STATE.load(Ordering::Relaxed) != word {
        WIFI_STATE.store(word, Ordering::Release);
        WIFI_READY.store(1, Ordering::Release);
    }
}

#[cfg(test)]
#[allow(dead_code)]
pub fn reset_for_test() {
    WIFI_READY.store(0, Ordering::Release);
    WIFI_STATE.store(0, Ordering::Release);
}

/// Exported PKU gate entry (`SYS_GATE` syscall 111, export 4).
///
/// Pure lock-free atomic read path: zero syscalls, zero locks, zero allocations,
/// zero MMIO, zero FP/SIMD, zero logging, zero panics. Returns `GATE_UNAVAILABLE`
/// when uninitialized, on unexpected arguments/opcodes, or on sentinel collision.
pub extern "C" fn net_state_entry(op: u64, b: u64, c: u64, d: u64) -> u64 {
    if (b | c | d) != 0 || op != QUERY_WIFI_STATE || WIFI_READY.load(Ordering::Acquire) == 0 {
        return GATE_UNAVAILABLE;
    }
    let val = WIFI_STATE.load(Ordering::Acquire);
    if is_gate_sentinel(val) {
        return GATE_UNAVAILABLE;
    }
    val
}

/// Registers [`net_state_entry`] under [`EXPORT_NET_WIFI_STATE`] for trusted
/// services holding a route to SexNet (`SLOT_NET`).
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
pub fn export() {
    let r = sex_pdx::gate::create(net_state_entry, EXPORT_NET_WIFI_STATE);
    sex_pdx::serial_record!(
        "[sexnet.gate.export] name=wifi_state export={} ok={} status={:#x}",
        EXPORT_NET_WIFI_STATE,
        r.is_ok() as u8,
        r.err().unwrap_or(0)
    );
}
