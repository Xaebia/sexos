// SPDX-License-Identifier: GPL-3.0-only
//! Production PKU call gate (`SYS_GATE` syscall 111, export 2): lock-free
//! read-only block metadata (`BLOCK_CAPACITY` and `BLOCK_LAYOUT`) served
//! directly from SexDrive's atomic snapshot without entering the kernel.
//!
//! Safety invariants enforced by `kernel/src/gate.rs`:
//! - [`block_meta_entry`] runs under SexDrive's PKU keys on the caller's
//!   per-task gate stack.
//! - It MUST NEVER invoke any syscall (syscalls return `IN_GATE`), take a
//!   blocking lock, allocate, touch MMIO, or panic.
//! - Only lock-free `AtomicU64::load(Ordering::Acquire)` reads and pure
//!   integer bit checks are performed.

use core::sync::atomic::{AtomicU64, Ordering};

/// SexDrive export number for production block metadata (export 1 is `EXPORT_PING`).
pub const EXPORT_BLOCK_META: u64 = 2;

/// Selector for `sex_pdx::BLOCK_CAPACITY` (device sectors available to SexOS).
pub const QUERY_CAPACITY: u64 = 4;
/// Selector for `sex_pdx::BLOCK_LAYOUT` (`kind | (disk_sectors << 8)`, or
/// `ERR_NO_DEVICE` once powered down).
pub const QUERY_LAYOUT: u64 = 7;
/// Mirrors `sex_pdx::BLOCK_ERR_NO_DEVICE`.
pub const ERR_NO_DEVICE: u64 = 4;

/// Mirrors `sex_pdx::gate::UNAVAILABLE`..=`DENIED` error sentinels.
pub const GATE_UNAVAILABLE: u64 = 0xFFFF_FFFF_FFFF_FFE0;
pub const GATE_IN_GATE: u64 = 0xFFFF_FFFF_FFFF_FFE1;
pub const GATE_PEER_DIED: u64 = 0xFFFF_FFFF_FFFF_FFE2;
pub const GATE_DENIED: u64 = u64::MAX;

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
const _: () = {
    assert!(EXPORT_BLOCK_META != sex_pdx::gate::EXPORT_PING);
    assert!(EXPORT_BLOCK_META >= 2 && EXPORT_BLOCK_META <= 255);
    assert!(QUERY_CAPACITY == sex_pdx::BLOCK_CAPACITY);
    assert!(QUERY_LAYOUT == sex_pdx::BLOCK_LAYOUT);
    assert!(ERR_NO_DEVICE == sex_pdx::BLOCK_ERR_NO_DEVICE);
    assert!(GATE_UNAVAILABLE == sex_pdx::gate::UNAVAILABLE);
    assert!(GATE_IN_GATE == sex_pdx::gate::IN_GATE);
    assert!(GATE_PEER_DIED == sex_pdx::gate::PEER_DIED);
    assert!(GATE_DENIED == sex_pdx::gate::DENIED);
};

/// True if `value` lies in the reserved `SYS_GATE` sentinel range
/// (`UNAVAILABLE..=DENIED`), which callers must treat as fallback-to-IPC.
#[inline(always)]
pub const fn is_gate_sentinel(value: u64) -> bool {
    value >= GATE_UNAVAILABLE
}

/// Packs a `BLOCK_LAYOUT` reply word: `kind` in the low byte, whole-disk sectors above it.
#[inline(always)]
#[allow(dead_code)]
pub const fn pack_layout(kind: u8, disk_sectors: u64) -> u64 {
    (kind as u64) | (disk_sectors << 8)
}

/// Unpacks a `BLOCK_LAYOUT` reply word into `(kind, disk_sectors)`.
#[inline(always)]
#[allow(dead_code)]
pub const fn unpack_layout(word: u64) -> (u8, u64) {
    ((word & 0xFF) as u8, word >> 8)
}

/// Computes the exact `BLOCK_LAYOUT` reply matching `service_next_request`:
/// returns `ERR_NO_DEVICE` once `DISK_POWERED_DOWN` is set, else `layout_word`.
#[inline(always)]
pub const fn effective_layout_reply(layout_word: u64, powered_down: bool) -> u64 {
    if powered_down {
        ERR_NO_DEVICE
    } else {
        layout_word
    }
}

/// 0 while SexDrive is still probing controllers/layout; 1 once valid geometry is published.
static READY: AtomicU64 = AtomicU64::new(0);
/// Published `BLOCK_CAPACITY` reply (valid even after `BLOCK_SHUTDOWN`).
static CAPACITY_REPLY: AtomicU64 = AtomicU64::new(0);
/// Published effective `BLOCK_LAYOUT` reply (already accounts for `powered_down`).
static LAYOUT_REPLY: AtomicU64 = AtomicU64::new(0);

/// Publishes probed block geometry and power state for lock-free Ring-3 gate reads.
///
/// Called on SexDrive's main task once storage probing completes (before serving)
/// and immediately after any `LENS` or `DISK_POWERED_DOWN` state transition.
pub fn publish(capacity_sectors: u64, layout_word: u64, powered_down: bool) {
    let effective_layout = effective_layout_reply(layout_word, powered_down);
    CAPACITY_REPLY.store(capacity_sectors, Ordering::Release);
    LAYOUT_REPLY.store(effective_layout, Ordering::Release);
    READY.store(1, Ordering::Release);
}

#[cfg(test)]
#[allow(dead_code)]
pub fn reset_for_test() {
    READY.store(0, Ordering::Release);
    CAPACITY_REPLY.store(0, Ordering::Release);
    LAYOUT_REPLY.store(0, Ordering::Release);
}

/// Exported PKU gate entry (`SYS_GATE` syscall 111, export 2).
///
/// Pure lock-free atomic read path: zero syscalls, zero locks, zero allocations,
/// zero panics. Returns `GATE_UNAVAILABLE` whenever SexDrive has not yet published
/// probed geometry, an argument is unexpected, or a value collides with a sentinel,
/// instructing the caller to fall back transparently to `pdx_call_recv`.
pub extern "C" fn block_meta_entry(op: u64, b: u64, c: u64, d: u64) -> u64 {
    if (b | c | d) != 0 || READY.load(Ordering::Acquire) == 0 {
        return GATE_UNAVAILABLE;
    }
    let val = match op {
        QUERY_CAPACITY => CAPACITY_REPLY.load(Ordering::Acquire),
        QUERY_LAYOUT => LAYOUT_REPLY.load(Ordering::Acquire),
        _ => return GATE_UNAVAILABLE,
    };
    if is_gate_sentinel(val) {
        return GATE_UNAVAILABLE;
    }
    val
}

/// Registers [`block_meta_entry`] under [`EXPORT_BLOCK_META`] for any trusted
/// service holding a route to SexDrive (`SLOT_BLOCK`).
#[cfg(all(target_arch = "x86_64", target_os = "none"))]
pub fn export() {
    let r = sex_pdx::gate::create(block_meta_entry, EXPORT_BLOCK_META);
    sex_pdx::serial_record!(
        "[sexdrive.gate.export] name=block_meta export={} ok={} status={:#x}",
        EXPORT_BLOCK_META,
        r.is_ok() as u8,
        r.err().unwrap_or(0)
    );
}
