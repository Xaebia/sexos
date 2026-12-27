// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! RPC function numbers and payloads for GSP-RM 535.113.01.

use crate::{wr16, wr32, wr64, Error};

pub const FN_UNLOADING_GUEST_DRIVER: u32 = 47;

/// Native 535.113.01 unload requests supported by nouveau on GA10x.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestDriverUnload {
    DriverExit,
    Suspend,
}

impl GuestDriverUnload {
    /// Encode rpc_unloading_guest_driver_v1F_07. The GC6 flag remains clear.
    /// Suspend requires separate saved-state DMA metadata for the booter.
    pub const fn payload(self) -> [u8; 8] {
        let (in_pm_transition, level) = match self {
            Self::DriverExit => (0, 0),
            Self::Suspend => (1, 3),
        };
        [in_pm_transition, 0, 0, 0, level, 0, 0, 0]
    }
}

pub const FN_GSP_SET_SYSTEM_INFO: u32 = 72;
pub const FN_SET_REGISTRY: u32 = 73;
pub const FN_CONTINUATION_RECORD: u32 = 71;

pub const FIRST_EVENT: u32 = 0x1000;
pub const EV_GSP_INIT_DONE: u32 = 0x1001;
pub const EV_GSP_RUN_CPU_SEQUENCER: u32 = 0x1002;
pub const EV_POST_EVENT: u32 = 0x1003;
pub const EV_RC_TRIGGERED: u32 = 0x1004;
pub const EV_MMU_FAULT_QUEUED: u32 = 0x1005;
pub const EV_OS_ERROR_LOG: u32 = 0x1006;
pub const EV_UCODE_LIBOS_PRINT: u32 = 0x100c;
pub const EV_PERF_BRIDGELESS_INFO_UPDATE: u32 = 0x100f;
pub const EV_GSP_SEND_USER_SHARED_DATA: u32 = 0x101b;
pub const EV_GSP_LOCKDOWN_NOTICE: u32 = 0x101d;

pub const SYSTEM_INFO_SIZE: usize = 664;

/// Where the GPU sits; the BAR addresses are CPU physical addresses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SystemInfo {
    pub bar0: u64,
    pub bar1: u64,
    /// BAR3 on Ampere ("instance memory" BAR, nouveau's BAR2_INST).
    pub bar_inst: u64,
    pub bus: u8,
    pub devfn: u8,
    /// An explicitly classified OS framebuffer inventory. None preserves the
    /// legacy unset wire field and supplies no evidence of VRAM ownership.
    pub boot_console: Option<crate::boot_console::BootConsole>,
    pub max_user_va: u64,
}

/// `GspSystemInfo` (664 bytes; ACPI method data left zero for now).
pub fn system_info(out: &mut [u8; SYSTEM_INFO_SIZE], i: &SystemInfo) {
    out.fill(0);
    wr64(out, 0, i.bar0);
    wr64(out, 8, i.bar1);
    wr64(out, 16, i.bar_inst);
    wr64(out, 24, ((i.bus as u64) << 8) | i.devfn as u64);
    if let Some(console) = i.boot_console { wr64(out, 48, console.bytes()); }
    wr64(out, 56, i.max_user_va);
    wr32(out, 64, crate::regs::PCI_CONFIG_MIRROR);
    wr32(out, 68, crate::regs::PCI_CONFIG_MIRROR_SIZE);
    wr32(out, HYPERVISOR_TYPE, HYPERVISOR_NONE);
}

/// `GspSystemInfo.hypervisorType`. Zero names Xen (`HYPERVISOR_TYPE`, nv-hypervisor.h), so
/// a zero-filled message tells the firmware it runs under Xen. NVIDIA's driver sends
/// `OS_HYPERVISOR_UNKNOWN` on a bare x17.
const HYPERVISOR_TYPE: usize = 0x25c;
pub const HYPERVISOR_NONE: u32 = 4;

pub const REG_TYPE_DWORD: u8 = 1;
const REG_ENTRY: usize = 16;

/// The firmware-side keys NVIDIA's own driver sends on the x17 (the other 30 it sends
/// configure its CPU side). It does not send nouveau's `RMDevidCheckIgnore`.
pub const DEFAULT_REGISTRY: &[(&str, u32)] = &[("RMSecBusResetEnable", 1), ("RMForcePcieConfigSave", 1),
    ("OpenRmEnableUnsupportedGpus", 1), ("RmLogonRC", 1)];

/// `PACKED_REGISTRY_TABLE` with dword entries; returns the payload length.
pub fn registry(out: &mut [u8], entries: &[(&str, u32)]) -> Result<usize, Error> {
    let mut strings = 8 + entries.len() * REG_ENTRY;
    let total = strings + entries.iter().map(|(k, _)| k.len() + 1).sum::<usize>();
    if out.len() < total { return Err(Error::BufferTooSmall { need: total, have: out.len() }); }
    out[..total].fill(0);
    wr32(out, 0, total as u32);
    wr32(out, 4, entries.len() as u32);
    for (i, (k, v)) in entries.iter().enumerate() {
        if k.len() + 1 > 64 { return Err(Error::Gsp("registry: key too long")); }
        let e = 8 + i * REG_ENTRY;
        wr32(out, e, strings as u32);
        out[e + 4] = REG_TYPE_DWORD;
        wr32(out, e + 8, *v);
        wr32(out, e + 12, 4);
        out[strings..strings + k.len()].copy_from_slice(k.as_bytes());
        strings += k.len() + 1;
    }
    let _ = wr16; // (kept for future payloads with u16 fields)
    Ok(total)
}

/// Maximum payload bytes carried in a single GSP message-queue element.
pub const MAX_RPC_PAYLOAD: usize = crate::msgq::MAX_RPC_PAYLOAD;

/// Maximum payload bytes carried in a single GSP message-queue element.
pub const fn max_rpc_payload() -> usize { MAX_RPC_PAYLOAD }

/// Most records a large RPC may use: a two-element scratch splits into at most
/// 3 records of [`MAX_RPC_PAYLOAD`].
pub const RPC_LARGE_MAX_RECORDS: usize = 3;

/// Slots of a transport's stale-reply ring: `(function, sequence)` pairs whose
/// late replies are dropped when they arrive.
pub const RPC_STALE_SLOTS: usize = 8;

/// Number of queue-element records needed for a `len`-byte RPC payload, matching
/// NVIDIA OpenRM `rpc.c _issueRpcLarge` (at least 1; records after record 0 are
/// `FN_CONTINUATION_RECORD`).
pub const fn rpc_records(len: usize) -> usize {
    if len == 0 {
        1
    } else {
        len.div_ceil(MAX_RPC_PAYLOAD)
    }
}

/// Payload byte range of record `k` within a `len`-byte large RPC.
pub fn rpc_record_span(len: usize, k: usize) -> core::ops::Range<usize> {
    let start = k.saturating_mul(MAX_RPC_PAYLOAD).min(len);
    start..start.saturating_add(MAX_RPC_PAYLOAD).min(len)
}

/// Function id carried by record `k`: `function` for record 0,
/// [`FN_CONTINUATION_RECORD`] (`71`) for records `1..N`.
pub const fn rpc_record_function(function: u32, k: usize) -> u32 {
    if k == 0 { function } else { FN_CONTINUATION_RECORD }
}

/// Remaining slice range in a `buf_len`-byte reply buffer after `got` bytes have
/// already been joined.
pub fn rpc_reply_slot(buf_len: usize, got: usize) -> core::ops::Range<usize> {
    got.min(buf_len)..buf_len
}

/// Record indices already on the queue whose replies will not be awaited when
/// sending or receiving stops at record `k`.
pub fn rpc_large_dropped(records: usize, k: usize, pushed: bool) -> core::ops::Range<usize> {
    if pushed {
        k.saturating_add(1).min(records)..records
    } else {
        0..k.min(records)
    }
}

/// Receive-loop decision after reply record `k` of `n` payload bytes arrives at
/// offset `got` in a `buf_len`-byte buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LargeReply {
    /// Wait for record `k + 1`; this many bytes are joined so far.
    Next(usize),
    /// The reply is complete with this many joined bytes.
    Done(usize),
    /// The record does not fit the buffer: total reply bytes needed (saturated).
    Overflow(usize),
}

/// Why [`rpc_large`] failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LargeRpcErr {
    /// Request requires more than [`RPC_LARGE_MAX_RECORDS`] records.
    TooLarge,
    /// Pushing a record failed: underlying error and whether an earlier record is
    /// already queued on the GPU.
    Push(Error, bool),
    /// Waiting for a reply record failed.
    Wait(Error),
    /// A reply record did not fit the caller's buffer: total reply bytes needed.
    Overflow(usize),
}

/// Transport backing [`rpc_large`], matching `nvdriver` commit `e496340f`.
pub trait LargeRpcIo {
    /// Allocate the next RPC sequence number.
    fn take_seq(&mut self) -> u32;
    /// Push one record (`function` for record 0, `FN_CONTINUATION_RECORD` after).
    fn push_record(&mut self, function: u32, payload: &[u8], seq: u32) -> Result<(), Error>;
    /// Wait for reply `(function, seq)` and copy up to `rx.len()` payload bytes
    /// into `rx`. Returns `(rpc_result, wire_payload_len)` where `wire_payload_len`
    /// is the full payload length carried by the record (may exceed `rx.len()`,
    /// causing [`LargeRpcErr::Overflow`] instead of silent truncation).
    fn wait_record(&mut self, function: u32, seq: u32, rx: &mut [u8]) -> Result<(u32, usize), Error>;
    /// Mark `(function, seq)` stale so its late reply is dropped when it arrives.
    fn mark_stale_record(&mut self, function: u32, seq: u32);
    /// Note a reply that ended before `tx_len` bytes were joined.
    fn note_early_end(&mut self, _function: u32, _joined: usize, _tx_len: usize) {}
}

/// Receive step of a large RPC, matching OpenRM `rpc.c _issueRpcLarge` and
/// `nvdriver` `e496340f`. The reply ends when joined bytes reach `tx_len`, on a
/// short record (`n < MAX_RPC_PAYLOAD`), or on the last record (`k + 1 >= records`).
pub fn rpc_large_reply(
    records: usize,
    tx_len: usize,
    buf_len: usize,
    k: usize,
    got: usize,
    n: usize,
) -> LargeReply {
    let Some(joined) = got.checked_add(n).filter(|&j| j <= buf_len) else {
        return LargeReply::Overflow(got.saturating_add(n));
    };
    if joined >= tx_len || n < MAX_RPC_PAYLOAD || k + 1 >= records {
        LargeReply::Done(joined)
    } else {
        LargeReply::Next(joined)
    }
}

/// Send `buf[..tx_len]` as 1..=[`RPC_LARGE_MAX_RECORDS`] records (record 0 with
/// `function`, records `1..N` with [`FN_CONTINUATION_RECORD`], sequential
/// sequence numbers) and join the reply records back into `buf`.
///
/// Returns `(rpc_result, joined_bytes)` from the final received record. Any
/// unsent/unawaited in-flight records on early end, wait error, or overflow are
/// marked stale via [`LargeRpcIo::mark_stale_record`].
pub fn rpc_large<T: LargeRpcIo>(
    io: &mut T,
    function: u32,
    buf: &mut [u8],
    tx_len: usize,
) -> Result<(u32, usize), LargeRpcErr> {
    let tx_len = tx_len.min(buf.len());
    let records = rpc_records(tx_len);
    if records > RPC_LARGE_MAX_RECORDS {
        return Err(LargeRpcErr::TooLarge);
    }
    let mut first = 0u32;
    for k in 0..records {
        let f = rpc_record_function(function, k);
        let span = rpc_record_span(tx_len, k);
        let seq = io.take_seq();
        if k == 0 {
            first = seq;
        }
        if let Err(e) = io.push_record(f, &buf[span], seq) {
            for j in rpc_large_dropped(records, k, false) {
                io.mark_stale_record(
                    rpc_record_function(function, j),
                    first.wrapping_add(j as u32),
                );
            }
            return Err(LargeRpcErr::Push(e, k > 0));
        }
    }

    let mut got = 0usize;
    let mut result = 0u32;
    let mut k = 0usize;
    while k < records {
        let f = rpc_record_function(function, k);
        let seq = first.wrapping_add(k as u32);
        let slot = rpc_reply_slot(buf.len(), got);
        match io.wait_record(f, seq, &mut buf[slot]) {
            Ok((res, n)) => {
                result = res;
                match rpc_large_reply(records, tx_len, buf.len(), k, got, n) {
                    LargeReply::Next(joined) => {
                        got = joined;
                        k += 1;
                    }
                    LargeReply::Done(joined) => {
                        if joined < tx_len {
                            io.note_early_end(function, joined, tx_len);
                        }
                        for j in rpc_large_dropped(records, k, true) {
                            io.mark_stale_record(
                                rpc_record_function(function, j),
                                first.wrapping_add(j as u32),
                            );
                        }
                        return Ok((result, joined));
                    }
                    LargeReply::Overflow(len) => {
                        for j in rpc_large_dropped(records, k, true) {
                            io.mark_stale_record(
                                rpc_record_function(function, j),
                                first.wrapping_add(j as u32),
                            );
                        }
                        return Err(LargeRpcErr::Overflow(len));
                    }
                }
            }
            Err(e) => {
                for j in rpc_large_dropped(records, k, true) {
                    io.mark_stale_record(
                        rpc_record_function(function, j),
                        first.wrapping_add(j as u32),
                    );
                }
                return Err(LargeRpcErr::Wait(e));
            }
        }
    }
    Ok((result, got))
}
