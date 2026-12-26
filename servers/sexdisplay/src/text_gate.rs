// SPDX-License-Identifier: GPL-3.0-only
//! Lock-free bulk UTF-8 text ring for `sexdisplay::EXPORT_DISPLAY_TEXT`.
//!
//! Producers contend via a non-blocking try-lock (`E_BUSY` immediately on
//! contention — never spin inside a PKU gate!) and advance the SPSC ring's
//! producer heads. `sexdisplay`'s main loop is the single consumer.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use sex_pdx::gate::{E_BUSY, E_INVALID, OK, OK_WAKE};
use sex_pdx::text_batch::{GatePacket, GATE_CHUNK_MAX};

pub const UTF8_RING_BYTES: usize = 16384;
pub const CMD_RING_SLOTS: usize = 512;
pub const DRAIN_LIMIT: usize = 512;

const _: () = assert!(UTF8_RING_BYTES.is_power_of_two());
const _: () = assert!(CMD_RING_SLOTS.is_power_of_two());

pub const CMD_BEGIN: u8 = 1;
pub const CMD_DATA24: u8 = 2;
pub const CMD_SELECT: u8 = 3;
pub const CMD_COMMIT: u8 = 4;
pub const CMD_LEGACY_CLEAR: u8 = 5;
pub const CMD_LEGACY_DRAW24: u8 = 6;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CmdSlot {
    pub kind: u8,
    pub sid: u16,
    pub len: u16,
    pub aux: u16,
    pub seq: u32,
    pub extra: u64,
}

impl CmdSlot {
    const EMPTY: Self = Self {
        kind: 0,
        sid: 0,
        len: 0,
        aux: 0,
        seq: 0,
        extra: 0,
    };
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StatsSnapshot {
    pub calls: u64,
    pub pushed_bytes: u64,
    pub wakes: u64,
    pub busy: u64,
    pub invalid: u64,
    pub cycles: u64,
}

pub struct GateStats {
    pub calls: AtomicU64,
    pub pushed_bytes: AtomicU64,
    pub wakes: AtomicU64,
    pub busy: AtomicU64,
    pub invalid: AtomicU64,
    pub cycles: AtomicU64,
}

impl GateStats {
    pub const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            pushed_bytes: AtomicU64::new(0),
            wakes: AtomicU64::new(0),
            busy: AtomicU64::new(0),
            invalid: AtomicU64::new(0),
            cycles: AtomicU64::new(0),
        }
    }

    pub fn snapshot(&self) -> StatsSnapshot {
        StatsSnapshot {
            calls: self.calls.load(Ordering::Relaxed),
            pushed_bytes: self.pushed_bytes.load(Ordering::Relaxed),
            wakes: self.wakes.load(Ordering::Relaxed),
            busy: self.busy.load(Ordering::Relaxed),
            invalid: self.invalid.load(Ordering::Relaxed),
            cycles: self.cycles.load(Ordering::Relaxed),
        }
    }
}

struct WriterGuard<'a>(&'a AtomicBool);
impl Drop for WriterGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

#[inline(always)]
fn cycles_now() -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

pub struct TextGateRing {
    writer_busy: AtomicBool,
    consumer_sleeping: AtomicBool,
    cmd_head: AtomicUsize,
    cmd_tail: AtomicUsize,
    byte_head: AtomicUsize,
    byte_tail: AtomicUsize,
    cmds: UnsafeCell<[CmdSlot; CMD_RING_SLOTS]>,
    utf8: UnsafeCell<[u8; UTF8_RING_BYTES]>,
    pub stats: GateStats,
}

// SAFETY: `writer_busy` CAS serializes all producers; `cmd_head`/`byte_head`
// are Release-stored only after writing into `cmds`/`utf8`, and the single
// consumer loads `cmd_head` with Acquire before reading slots and advancing tails.
unsafe impl Send for TextGateRing {}
unsafe impl Sync for TextGateRing {}

impl TextGateRing {
    pub const fn new() -> Self {
        Self {
            writer_busy: AtomicBool::new(false),
            consumer_sleeping: AtomicBool::new(false),
            cmd_head: AtomicUsize::new(0),
            cmd_tail: AtomicUsize::new(0),
            byte_head: AtomicUsize::new(0),
            byte_tail: AtomicUsize::new(0),
            cmds: UnsafeCell::new([CmdSlot::EMPTY; CMD_RING_SLOTS]),
            utf8: UnsafeCell::new([0u8; UTF8_RING_BYTES]),
            stats: GateStats::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.cmd_head.load(Ordering::Acquire) == self.cmd_tail.load(Ordering::Relaxed)
    }

    /// Dekker consumer-side half before entering `sys_wait_self*`:
    /// stores `consumer_sleeping = true` (`SeqCst`), then re-checks the ring.
    /// Returns `true` (and clears `consumer_sleeping`) if items arrived in the
    /// window so the consumer MUST drain instead of sleeping.
    #[inline]
    pub fn begin_sleep_check(&self) -> bool {
        self.consumer_sleeping.store(true, Ordering::SeqCst);
        let has_work =
            self.cmd_head.load(Ordering::SeqCst) != self.cmd_tail.load(Ordering::Relaxed);
        if has_work {
            self.consumer_sleeping.store(false, Ordering::Release);
        }
        has_work
    }

    /// Clears `consumer_sleeping` after returning from sleep.
    #[inline]
    pub fn end_sleep(&self) {
        self.consumer_sleeping.store(false, Ordering::Release);
    }

    /// Expose `consumer_sleeping` state for host Dekker unit tests.
    #[cfg(test)]
    pub fn set_sleeping_for_test(&self, sleeping: bool) {
        self.consumer_sleeping.store(sleeping, Ordering::SeqCst);
    }

    /// Force contention flag for host tests simulating a concurrent preempted writer.
    #[cfg(test)]
    pub fn set_busy_for_test(&self, busy: bool) {
        self.writer_busy.store(busy, Ordering::Release);
    }

    /// Lock-free, zero-syscall producer entrypoint called inside `EXPORT_DISPLAY_TEXT`.
    /// Returns `OK` (already non-empty), `OK_WAKE` (`empty -> non-empty` transition),
    /// `E_BUSY` (contention or ring full — never spins!), or `E_INVALID`.
    pub fn push_raw(&self, a0: u64, a1: u64, a2: u64, a3: u64) -> u64 {
        let t0 = cycles_now();
        let Some(pkt) = GatePacket::decode(a0, a1, a2, a3) else {
            self.stats.invalid.fetch_add(1, Ordering::Relaxed);
            return E_INVALID;
        };

        if self
            .writer_busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            self.stats.busy.fetch_add(1, Ordering::Relaxed);
            return E_BUSY;
        }
        let _guard = WriterGuard(&self.writer_busy);

        let head = self.cmd_head.load(Ordering::Relaxed);
        let tail = self.cmd_tail.load(Ordering::Acquire);
        let used_cmds = head.wrapping_sub(tail);
        if used_cmds >= CMD_RING_SLOTS {
            self.stats.busy.fetch_add(1, Ordering::Relaxed);
            return E_BUSY;
        }

        let (slot, payload): (CmdSlot, &[u8]) = match &pkt {
            GatePacket::Begin {
                sid,
                sequence,
                len,
                color,
            } => (
                CmdSlot {
                    kind: CMD_BEGIN,
                    sid: *sid,
                    len: *len as u16,
                    aux: 0,
                    seq: *sequence,
                    extra: *color as u64,
                },
                &[],
            ),
            GatePacket::Data24 {
                sid,
                seq_low27,
                offset,
                count,
                bytes,
            } => (
                CmdSlot {
                    kind: CMD_DATA24,
                    sid: *sid,
                    len: *count as u16,
                    aux: *offset as u16,
                    seq: *seq_low27,
                    extra: 0,
                },
                &bytes[..*count],
            ),
            GatePacket::Select {
                sid,
                sequence,
                start,
                end,
            } => (
                CmdSlot {
                    kind: CMD_SELECT,
                    sid: *sid,
                    len: *start as u16,
                    aux: *end as u16,
                    seq: *sequence,
                    extra: 0,
                },
                &[],
            ),
            GatePacket::Commit {
                sid,
                sequence,
                hash,
            } => (
                CmdSlot {
                    kind: CMD_COMMIT,
                    sid: *sid,
                    len: 0,
                    aux: 0,
                    seq: *sequence,
                    extra: *hash,
                },
                &[],
            ),
            GatePacket::LegacyClear { sid } => (
                CmdSlot {
                    kind: CMD_LEGACY_CLEAR,
                    sid: *sid,
                    len: 0,
                    aux: 0,
                    seq: 0,
                    extra: 0,
                },
                &[],
            ),
            GatePacket::LegacyDraw24 {
                sid,
                offset,
                count,
                color,
                bytes,
            } => (
                CmdSlot {
                    kind: CMD_LEGACY_DRAW24,
                    sid: *sid,
                    len: *count as u16,
                    aux: *offset as u16,
                    seq: 0,
                    extra: *color as u64,
                },
                &bytes[..*count],
            ),
        };

        let payload_len = payload.len();
        let b_head = self.byte_head.load(Ordering::Relaxed);
        let b_tail = self.byte_tail.load(Ordering::Acquire);
        let used_bytes = b_head.wrapping_sub(b_tail);
        if used_bytes + payload_len > UTF8_RING_BYTES {
            self.stats.busy.fetch_add(1, Ordering::Relaxed);
            return E_BUSY;
        }

        if payload_len > 0 {
            let mask = UTF8_RING_BYTES - 1;
            let utf8 = unsafe { &mut *self.utf8.get() };
            for (i, &b) in payload.iter().enumerate() {
                utf8[b_head.wrapping_add(i) & mask] = b;
            }
            self.byte_head
                .store(b_head.wrapping_add(payload_len), Ordering::Release);
        }

        unsafe {
            (*self.cmds.get())[head & (CMD_RING_SLOTS - 1)] = slot;
        }
        self.cmd_head.store(head.wrapping_add(1), Ordering::Release);
        core::sync::atomic::fence(Ordering::SeqCst);
        let need_wake = self.consumer_sleeping.load(Ordering::SeqCst)
            || self.cmd_tail.load(Ordering::Relaxed) == head;

        self.stats.calls.fetch_add(1, Ordering::Relaxed);
        if payload_len > 0 {
            self.stats
                .pushed_bytes
                .fetch_add(payload_len as u64, Ordering::Relaxed);
        }
        if need_wake {
            self.stats.wakes.fetch_add(1, Ordering::Relaxed);
        }
        self.stats
            .cycles
            .fetch_add(cycles_now().wrapping_sub(t0), Ordering::Relaxed);

        if need_wake {
            OK_WAKE
        } else {
            OK
        }
    }

    /// Single-consumer pop called by `sexdisplay`'s main loop.
    pub fn pop(&self, utf8_out: &mut [u8; GATE_CHUNK_MAX]) -> Option<CmdSlot> {
        let head = self.cmd_head.load(Ordering::Acquire);
        let tail = self.cmd_tail.load(Ordering::Relaxed);
        if head == tail {
            return None;
        }
        let slot = unsafe { (*self.cmds.get())[tail & (CMD_RING_SLOTS - 1)] };
        if matches!(slot.kind, CMD_DATA24 | CMD_LEGACY_DRAW24) {
            let n = (slot.len as usize).min(GATE_CHUNK_MAX);
            let b_tail = self.byte_tail.load(Ordering::Relaxed);
            let mask = UTF8_RING_BYTES - 1;
            let utf8 = unsafe { &*self.utf8.get() };
            for (i, out) in utf8_out[..n].iter_mut().enumerate() {
                *out = utf8[b_tail.wrapping_add(i) & mask];
            }
            self.byte_tail
                .store(b_tail.wrapping_add(n), Ordering::Release);
        }
        self.cmd_tail.store(tail.wrapping_add(1), Ordering::Release);
        Some(slot)
    }
}
