// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Pure, zero-allocation GSP-RM Xid event parser, pairing queue, fast-path RC
//! ack latch, and stock `NVRM: Xid` line formatter.
//!
//! Ported from MIT-licensed `nvdriver/nvdriver` `src/nvidia/src/gpu/gsp_xid.rs`
//! (commits `db694c11`, `a38d1516`, issues `#1536` and `#2588`).
//!
//! GSP-RM emits two events for a single robust-channel (RC) fault:
//! 1. `EV_OS_ERROR_LOG` (`rpc_os_error_log_v17_00`) carrying the human-readable
//!    `errString`, followed by
//! 2. `EV_RC_TRIGGERED` (`rpc_rc_triggered_v17_02`) carrying the engine, channel,
//!    Xid, scope, and partition ID.
//!
//! When `EV_OS_ERROR_LOG` is queued, [`XidQueue`] arms a single-slot
//! `texted_latch` for `(xid, chid)` so the immediately following matching
//! `EV_RC_TRIGGERED` does not emit a duplicate Xid line. The latch is cleared
//! once matched so a *later* RC with the same `(xid, chid)` prints normally.
//!
//! On the fast path (`XID_FAST_PATH == 141`, `ROBUST_CHANNEL_FAST_PATH_ERROR`),
//! GSP-RM sends an `EV_RC_TRIGGERED` that is merely a notifier-write
//! acknowledgement, not an error. In addition to ignoring Xid 141,
//! [`XidQueue::fast_path_rc`] clears `texted_latch` (`nvdriver #2588`) so an
//! early fast-path ack cannot leave a stale latch armed to swallow a later real
//! RC of the same `(xid, chid)`.

#![forbid(unsafe_code)]

use crate::{rd16, rd32};

/// `ROBUST_CHANNEL_FAST_PATH_ERROR` — GSP-RM notifier-write acknowledgement,
/// not an actual GPU error.
pub const XID_FAST_PATH: u32 = 141;

/// Exact wire size in bytes of R535 `rpc_rc_triggered_v17_02`.
pub const RC_TRIGGERED_LEN: usize = 20;

/// Fixed header size in bytes of R535 `rpc_os_error_log_v17_00`
/// (`exceptType`, `runlistId`, `chid`).
pub const OS_ERROR_LOG_HEADER_LEN: usize = 12;

/// Maximum length in bytes of `errString` in R535 `rpc_os_error_log_v17_00`.
pub const OS_ERROR_LOG_STR_LEN: usize = 0x100;

/// Sentinel channel ID emitted by firmware when an error log is not bound to a
/// specific channel.
pub const NO_CHANNEL: u32 = u32::MAX;

/// Sanitize a single byte into printable ASCII (`0x20..=0x7e`), replacing
/// control characters (including `\n`, `\r`, `\t`, `\x1b`, DEL) and non-ASCII
/// bytes with ASCII space so log injection and invalid UTF-8 are impossible.
#[inline]
const fn sanitize_ascii(b: u8) -> u8 {
    if b >= 0x20 && b <= 0x7e {
        b
    } else {
        b' '
    }
}

/// Decoded R535 `rpc_rc_triggered_v17_02` payload (20 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RcTriggered {
    pub engine: u32,
    pub chid: u32,
    pub xid: u32,
    pub scope: u32,
    pub partition: u16,
}

impl RcTriggered {
    /// Parse an exact 20-byte `rpc_rc_triggered_v17_02` payload.
    ///
    /// Bytes `18..20` are trailing structure padding and are ignored.
    pub fn parse(payload: &[u8]) -> Option<Self> {
        if payload.len() != RC_TRIGGERED_LEN {
            return None;
        }
        Some(Self {
            engine: rd32(payload, 0)?,
            chid: rd32(payload, 4)?,
            xid: rd32(payload, 8)?,
            scope: rd32(payload, 12)?,
            partition: rd16(payload, 16)?,
        })
    }
}

/// Decoded R535 `rpc_os_error_log_v17_00` payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OsErrorLog {
    pub xid: u32,
    pub runlist: u32,
    pub chid: u32,
    err_string: [u8; OS_ERROR_LOG_STR_LEN],
    err_len: u16,
}

impl OsErrorLog {
    /// Parse an `rpc_os_error_log_v17_00` payload (`exceptType`, `runlistId`,
    /// `chid`, followed by NUL-terminated `errString[0x100]`).
    ///
    /// Copies at most [`OS_ERROR_LOG_STR_LEN`] bytes stopping at the first NUL,
    /// sanitizing non-printable bytes to ASCII space so the message is always
    /// valid single-line ASCII. Never panics.
    pub fn parse(payload: &[u8]) -> Option<Self> {
        if payload.len() < OS_ERROR_LOG_HEADER_LEN {
            return None;
        }
        let xid = rd32(payload, 0)?;
        let runlist = rd32(payload, 4)?;
        let chid = rd32(payload, 8)?;
        let tail = &payload[OS_ERROR_LOG_HEADER_LEN..];
        let bounded = &tail[..tail.len().min(OS_ERROR_LOG_STR_LEN)];
        let len = bounded.iter().position(|&b| b == 0).unwrap_or(bounded.len());

        let mut err_string = [0u8; OS_ERROR_LOG_STR_LEN];
        let mut i = 0;
        while i < len {
            err_string[i] = sanitize_ascii(bounded[i]);
            i += 1;
        }
        Some(Self {
            xid,
            runlist,
            chid,
            err_string,
            err_len: len as u16,
        })
    }

    /// Raw sanitized ASCII bytes of `errString` without trailing NUL.
    pub fn text_bytes(&self) -> &[u8] {
        &self.err_string[..self.err_len as usize]
    }

    /// Printable single-line ASCII view of `errString`.
    pub fn text(&self) -> &str {
        core::str::from_utf8(self.text_bytes()).unwrap_or("")
    }
}

/// PCI bus/device/function address for Xid log formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciLocation {
    pub domain: u16,
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
}

impl PciLocation {
    /// Construct a validated PCI location (`dev < 32 && func < 8`).
    pub const fn new(domain: u16, bus: u8, dev: u8, func: u8) -> Option<Self> {
        if dev < 32 && func < 8 {
            Some(Self {
                domain,
                bus,
                dev,
                func,
            })
        } else {
            None
        }
    }

    /// Return `true` when `dev < 32 && func < 8`.
    pub const fn is_valid(self) -> bool {
        self.dev < 32 && self.func < 8
    }
}

/// Which GSP-RM event produced an [`XidReport`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XidSource {
    OsErrorLog,
    RcTriggered,
}

/// Unified queued Xid report derived from either `EV_OS_ERROR_LOG` or
/// `EV_RC_TRIGGERED`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XidReport {
    pub source: XidSource,
    pub xid: u32,
    pub chid: u32,
    pub runlist: Option<u32>,
    pub engine: Option<u32>,
    pub scope: Option<u32>,
    pub partition: Option<u16>,
    text: [u8; OS_ERROR_LOG_STR_LEN],
    text_len: u16,
}

impl XidReport {
    /// Build a report from a decoded `OsErrorLog`.
    pub fn from_os_error_log(log: &OsErrorLog) -> Self {
        Self {
            source: XidSource::OsErrorLog,
            xid: log.xid,
            chid: log.chid,
            runlist: Some(log.runlist),
            engine: None,
            scope: None,
            partition: None,
            text: log.err_string,
            text_len: log.err_len,
        }
    }

    /// Build a report from a decoded `RcTriggered`.
    pub const fn from_rc_triggered(rc: &RcTriggered) -> Self {
        Self {
            source: XidSource::RcTriggered,
            xid: rc.xid,
            chid: rc.chid,
            runlist: None,
            engine: Some(rc.engine),
            scope: Some(rc.scope),
            partition: Some(rc.partition),
            text: [0u8; OS_ERROR_LOG_STR_LEN],
            text_len: 0,
        }
    }

    /// Printable single-line ASCII text carried by the report (empty for
    /// `RcTriggered` reports).
    pub fn text(&self) -> &str {
        core::str::from_utf8(&self.text[..self.text_len as usize]).unwrap_or("")
    }

    /// Raw text bytes carried by the report (empty for `RcTriggered` reports).
    pub fn text_bytes(&self) -> &[u8] {
        &self.text[..self.text_len as usize]
    }
}

/// Disposition returned by [`XidQueue::push_os_error_log`] and
/// [`XidQueue::push_rc_triggered`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushOutcome {
    /// Report was inserted into the queue.
    Queued,
    /// `EV_RC_TRIGGERED` matched the armed `texted_latch` and was suppressed;
    /// the latch has been cleared.
    Suppressed,
    /// `EV_RC_TRIGGERED` carried [`XID_FAST_PATH`] (141) and was ignored;
    /// `fast_path_rc()` cleared `texted_latch`.
    IgnoredFastPath,
    /// Queue was full (or zero-capacity); `dropped` was incremented.
    Dropped,
}

/// Fixed-capacity, zero-allocation FIFO queue pairing `EV_OS_ERROR_LOG` and
/// `EV_RC_TRIGGERED` events with the `nvdriver #2588` fast-path RC ack latch.
#[derive(Clone, Debug)]
pub struct XidQueue<const N: usize> {
    slots: [Option<XidReport>; N],
    head: usize,
    len: usize,
    dropped: u64,
    texted_latch: Option<(u32, u32)>,
}

impl<const N: usize> Default for XidQueue<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> XidQueue<N> {
    const EMPTY_SLOT: Option<XidReport> = None;

    /// Construct an empty queue with no armed latch and zero drops.
    pub const fn new() -> Self {
        Self {
            slots: [Self::EMPTY_SLOT; N],
            head: 0,
            len: 0,
            dropped: 0,
            texted_latch: None,
        }
    }

    /// Enqueue a texted `EV_OS_ERROR_LOG` report and arm `texted_latch` for
    /// `(log.xid, log.chid)` so the immediately following matching
    /// `EV_RC_TRIGGERED` does not emit a duplicate line.
    ///
    /// When the queue is full the report is dropped, `dropped` saturates up by
    /// one, and `texted_latch` is left untouched so the following RC is not
    /// silently swallowed.
    pub fn push_os_error_log(&mut self, log: &OsErrorLog) -> PushOutcome {
        let report = XidReport::from_os_error_log(log);
        let outcome = self.push_raw(report);
        if outcome == PushOutcome::Queued {
            self.texted_latch = Some((log.xid, log.chid));
        }
        outcome
    }

    /// Handle an `EV_RC_TRIGGERED` report.
    ///
    /// - If `rc.xid == XID_FAST_PATH` (141), calls [`Self::fast_path_rc`] to
    ///   disarm `texted_latch` and ignores the notification.
    /// - If `texted_latch == Some((rc.xid, rc.chid))`, clears the latch (so a
    ///   *later* RC of the same `(xid, chid)` prints) and suppresses the
    ///   duplicate.
    /// - Otherwise queues the RC report (dropping with saturating accounting if
    ///   full).
    pub fn push_rc_triggered(&mut self, rc: &RcTriggered) -> PushOutcome {
        if rc.xid == XID_FAST_PATH {
            self.fast_path_rc();
            return PushOutcome::IgnoredFastPath;
        }
        if self.texted_latch == Some((rc.xid, rc.chid)) {
            self.texted_latch = None;
            return PushOutcome::Suppressed;
        }
        self.push_raw(XidReport::from_rc_triggered(rc))
    }

    /// Disarm `texted_latch` for the fast-path RC ack (`nvdriver #2588`).
    ///
    /// Call this whenever a fast-path ack is handled before the queue sees
    /// `EV_RC_TRIGGERED` with [`XID_FAST_PATH`] so a subsequent real RC of the
    /// same `(xid, chid)` cannot lose its diagnostic line. Returns `true` if a
    /// previously armed latch was cleared.
    pub fn fast_path_rc(&mut self) -> bool {
        self.texted_latch.take().is_some()
    }

    /// Remove and return the oldest queued report.
    pub fn pop(&mut self) -> Option<XidReport> {
        if N == 0 || self.len == 0 {
            return None;
        }
        let report = self.slots[self.head].take();
        self.head = (self.head + 1) % N;
        self.len -= 1;
        report
    }

    /// Borrow the oldest queued report without removing it.
    pub fn front(&self) -> Option<&XidReport> {
        if N == 0 || self.len == 0 {
            return None;
        }
        self.slots[self.head].as_ref()
    }

    /// Number of queued reports.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Return `true` when the queue contains no reports.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Maximum number of reports held by the queue.
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Saturating count of reports dropped because the queue was full.
    pub const fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Currently armed deduplication latch `(xid, chid)`, if any.
    pub const fn latch(&self) -> Option<(u32, u32)> {
        self.texted_latch
    }

    fn push_raw(&mut self, report: XidReport) -> PushOutcome {
        if N == 0 || self.len == N {
            self.dropped = self.dropped.saturating_add(1);
            return PushOutcome::Dropped;
        }
        let tail = (self.head + self.len) % N;
        self.slots[tail] = Some(report);
        self.len += 1;
        PushOutcome::Queued
    }
}

/// Concise stock-style fallback description when an `XidReport` carries no
/// `errString` (for example, an unsuppressed `EV_RC_TRIGGERED`).
const fn default_xid_text(xid: u32) -> &'static [u8] {
    match xid {
        13 => b"Graphics Exception",
        31 => b"MMU Fault",
        32 => b"Invalid or corrupted push buffer stream",
        109 => b"CTX SWITCH TIMEOUT",
        _ => b"RC triggered",
    }
}

/// Format a stock-style Xid line into `out`:
/// `NVRM: Xid (PCI:dddd:bb:dd.f): <xid>, [Ch <chid>, ]<text>`.
///
/// Strictly bounds-checked against `out.len()`, never panics, always writes
/// valid single-line printable ASCII (so truncation never splits UTF-8 and log
/// injection via `\n`/`\r`/control bytes is impossible). Returns the number of
/// bytes written, or `0` if `pci` fails validation (`dev >= 32 || func >= 8`).
pub fn format_xid_line(out: &mut [u8], pci: PciLocation, report: &XidReport) -> usize {
    if !pci.is_valid() {
        return 0;
    }
    let mut w = AsciiWriter { buf: out, pos: 0 };
    w.push_bytes(b"NVRM: Xid (PCI:");
    w.push_hex_u16(pci.domain);
    w.push_byte(b':');
    w.push_hex_u8(pci.bus);
    w.push_byte(b':');
    w.push_hex_u8(pci.dev);
    w.push_byte(b'.');
    w.push_hex_nibble(pci.func);
    w.push_bytes(b"): ");
    w.push_dec_u32(report.xid);
    w.push_bytes(b", ");
    if report.chid != NO_CHANNEL {
        w.push_bytes(b"Ch ");
        w.push_dec_u32(report.chid);
        w.push_bytes(b", ");
    }
    let text = if report.text_len > 0 {
        report.text_bytes()
    } else {
        default_xid_text(report.xid)
    };
    w.push_sanitized(text);
    w.pos
}

struct AsciiWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> AsciiWriter<'a> {
    #[inline]
    fn push_byte(&mut self, b: u8) {
        if self.pos < self.buf.len() {
            self.buf[self.pos] = b;
            self.pos += 1;
        }
    }

    #[inline]
    fn push_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            if self.pos >= self.buf.len() {
                break;
            }
            self.buf[self.pos] = b;
            self.pos += 1;
        }
    }

    #[inline]
    fn push_sanitized(&mut self, bytes: &[u8]) {
        for &b in bytes {
            if self.pos >= self.buf.len() {
                break;
            }
            self.buf[self.pos] = sanitize_ascii(b);
            self.pos += 1;
        }
    }

    #[inline]
    fn push_hex_nibble(&mut self, n: u8) {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        self.push_byte(HEX[(n & 0x0f) as usize]);
    }

    #[inline]
    fn push_hex_u8(&mut self, v: u8) {
        self.push_hex_nibble(v >> 4);
        self.push_hex_nibble(v);
    }

    #[inline]
    fn push_hex_u16(&mut self, v: u16) {
        self.push_hex_u8((v >> 8) as u8);
        self.push_hex_u8(v as u8);
    }

    fn push_dec_u32(&mut self, mut v: u32) {
        let mut digits = [0u8; 10];
        let mut len = 0usize;
        if v == 0 {
            self.push_byte(b'0');
            return;
        }
        while v > 0 {
            digits[len] = b'0' + (v % 10) as u8;
            v /= 10;
            len += 1;
        }
        while len > 0 {
            len -= 1;
            self.push_byte(digits[len]);
        }
    }
}
