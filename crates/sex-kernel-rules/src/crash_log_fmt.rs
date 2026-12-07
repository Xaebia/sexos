// SPDX-License-Identifier: GPL-3.0-only
//! Pure crash-log ring buffer, 512-byte wire record encoding/validation, pstore layout,
//! boot-note & diagnostic record formatting, and crash-log syscall policy state machines.
//!
//! No hardware access, no kernel locks, no allocation — plain `core` data and atomics.

use core::fmt::{self, Write};
use core::sync::atomic::{AtomicU32, Ordering};

/// Physical home of the kept stop: 48 MiB, low enough to be RAM on any PC, above where
/// firmware and the boot allocator's first pages live, and the same on every start.
pub const PSTORE_PHYS: u64 = 0x0300_0000;
pub const PSTORE_BYTES: u64 = 8192;
pub const TAIL_BYTES: usize = 4096;
pub const PSTORE_MAGIC: [u8; 8] = *b"SEXPSTR1";
/// Page 0: magic, state, the record at 64, the tail's checksum at 576. Page 1: the tail.
pub const STATE_EMPTY: u64 = 0;
pub const STATE_STOPPED: u64 = 1;
pub const PSTORE_RECORD_OFF: usize = 64;
pub const PSTORE_TAIL_SUM_OFF: usize = 576;
pub const PSTORE_TAIL_OFF: usize = 4096;

/// Wire constants mirrored from `sex_pdx::crash_log` (pure `core`, no extra crate deps).
pub const RECORD_BYTES: usize = 512;
pub const RECORD_MAGIC: [u8; 8] = *b"SEXCRSH1";
pub const KERNEL_CAPACITY: usize = 64;
/// Ring places adopted history may never take: room for this start's own records.
pub const ADOPT_RESERVE: usize = 16;
pub const LOG_CHUNK: usize = 1024;
pub const HOTSWAP_MAX_BYTES: usize = 8 * 1024 * 1024;
pub const PROBE_BUSY: u64 = 1 << 8;
pub const PROBE_HANG: u64 = 1 << 9;

pub const KIND_KERNEL_STOP: u8 = 1;
pub const KIND_SERVICE_FAULT: u8 = 2;
pub const KIND_PROGRAM_FAULT: u8 = 3;
pub const KIND_SERVICE_RESTART: u8 = 4;
pub const KIND_SERVICE_GAVE_UP: u8 = 5;
pub const FLAG_EARLIER: u8 = 1;

pub const OP_READ: u64 = 0;
pub const OP_STATUS: u64 = 1;
pub const OP_ADOPT: u64 = 2;
pub const OP_PROBE_FAULT: u64 = 3;
pub const OP_RESTARTS: u64 = 4;
pub const OP_KEEP: u64 = 5;
pub const OP_LOG_HEAD: u64 = 6;
pub const OP_LOG_TAIL: u64 = 7;
pub const OP_HOTSWAP: u64 = 8;
pub const OP_HOTSWAP_PART: u64 = 9;

pub const OK: u64 = 0;
pub const DENIED: u64 = 1;
pub const NOT_FOUND: u64 = 2;
pub const INVALID: u64 = 3;
pub const FULL: u64 = 4;

pub const FILES_PD: u32 = 11;
pub const SHELL_PD: u32 = 3;

/// Field offsets in the 512-byte crash record wire format (`sex_pdx::crash_log`).
mod rec_at {
    pub const MAGIC: usize = 0;
    pub const BOOT: usize = 8;
    pub const SEQ: usize = 16;
    pub const KIND: usize = 20;
    pub const FLAGS: usize = 21;
    pub const PD: usize = 24;
    pub const VECTOR: usize = 28;
    pub const RIP: usize = 32;
    pub const ADDR: usize = 40;
    pub const ERROR: usize = 48;
    pub const UPTIME_MS: usize = 56;
    pub const NAME: usize = 72;
    pub const MESSAGE_LEN: usize = 88;
    pub const MESSAGE: usize = 90;
    pub const CHECKSUM: usize = 504;
    pub const NAME_BYTES: usize = 16;
    pub const MESSAGE_BYTES: usize = CHECKSUM - MESSAGE;
}

/// Fixed-capacity text buffer with silent truncation on overflow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextBuf<const N: usize> {
    bytes: [u8; N],
    len: usize,
}

impl<const N: usize> TextBuf<N> {
    pub const fn new() -> Self {
        Self { bytes: [0; N], len: 0 }
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

impl<const N: usize> Default for TextBuf<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> Write for TextBuf<N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for &b in s.as_bytes() {
            if self.len == N {
                break;
            }
            self.bytes[self.len] = b;
            self.len += 1;
        }
        Ok(())
    }
}

/// Mix TSC and optional RDRAND entropy into a guaranteed-nonzero boot identifier.
pub const fn mix_boot_id(tsc: u64, rdrand: Option<u64>) -> u64 {
    let id = match rdrand {
        Some(r) => tsc ^ r,
        None => tsc,
    };
    id | 1
}

/// FNV-1a 64-bit checksum for crash records and the pstore log tail.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes([
        b[at], b[at + 1], b[at + 2], b[at + 3], b[at + 4], b[at + 5], b[at + 6], b[at + 7],
    ])
}

/// Validate a 512-byte crash record wire image (magic, checksum, kind, message length).
pub fn wire_record_valid(b: &[u8]) -> bool {
    if b.len() < RECORD_BYTES || b[..8] != RECORD_MAGIC {
        return false;
    }
    if u64_at(b, rec_at::CHECKSUM) != fnv1a_64(&b[..rec_at::CHECKSUM]) {
        return false;
    }
    let kind = b[rec_at::KIND];
    if !(KIND_KERNEL_STOP..=KIND_SERVICE_GAVE_UP).contains(&kind) {
        return false;
    }
    let len = u16::from_le_bytes([b[rec_at::MESSAGE_LEN], b[rec_at::MESSAGE_LEN + 1]]) as usize;
    len <= rec_at::MESSAGE_BYTES
}

/// Encode a 512-byte crash record in the `sex_pdx::crash_log` wire format.
#[allow(clippy::too_many_arguments)]
pub fn encode_wire_record(
    boot: u64,
    seq: u32,
    kind: u8,
    flags: u8,
    pd: u32,
    vector: u32,
    rip: u64,
    addr: u64,
    error: u64,
    uptime_ms: u64,
    name: &str,
    message: &[u8],
) -> [u8; RECORD_BYTES] {
    let mut out = [0u8; RECORD_BYTES];
    out[rec_at::MAGIC..rec_at::MAGIC + 8].copy_from_slice(&RECORD_MAGIC);
    out[rec_at::BOOT..rec_at::BOOT + 8].copy_from_slice(&boot.to_le_bytes());
    out[rec_at::SEQ..rec_at::SEQ + 4].copy_from_slice(&seq.to_le_bytes());
    out[rec_at::KIND] = kind;
    out[rec_at::FLAGS] = flags;
    out[rec_at::PD..rec_at::PD + 4].copy_from_slice(&pd.to_le_bytes());
    out[rec_at::VECTOR..rec_at::VECTOR + 4].copy_from_slice(&vector.to_le_bytes());
    out[rec_at::RIP..rec_at::RIP + 8].copy_from_slice(&rip.to_le_bytes());
    out[rec_at::ADDR..rec_at::ADDR + 8].copy_from_slice(&addr.to_le_bytes());
    out[rec_at::ERROR..rec_at::ERROR + 8].copy_from_slice(&error.to_le_bytes());
    out[rec_at::UPTIME_MS..rec_at::UPTIME_MS + 8].copy_from_slice(&uptime_ms.to_le_bytes());
    let name_len = name.len().min(rec_at::NAME_BYTES);
    out[rec_at::NAME..rec_at::NAME + name_len].copy_from_slice(&name.as_bytes()[..name_len]);
    let mut msg_len = 0usize;
    for &b in message {
        if msg_len >= rec_at::MESSAGE_BYTES {
            break;
        }
        out[rec_at::MESSAGE + msg_len] = if b == b'\n' || (0x20..0x7f).contains(&b) { b } else { b'?' };
        msg_len += 1;
    }
    out[rec_at::MESSAGE_LEN..rec_at::MESSAGE_LEN + 2]
        .copy_from_slice(&(msg_len as u16).to_le_bytes());
    let sum = fnv1a_64(&out[..rec_at::CHECKSUM]);
    out[rec_at::CHECKSUM..rec_at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
    out
}

/// Set `FLAG_EARLIER` on a validated wire record and recompute its checksum.
fn mark_wire_earlier(rec: &mut [u8; RECORD_BYTES]) {
    rec[rec_at::FLAGS] |= FLAG_EARLIER;
    let sum = fnv1a_64(&rec[..rec_at::CHECKSUM]);
    rec[rec_at::CHECKSUM..rec_at::CHECKSUM + 8].copy_from_slice(&sum.to_le_bytes());
}

fn wire_same_event(a: &[u8; RECORD_BYTES], b: &[u8; RECORD_BYTES]) -> bool {
    u64_at(a, rec_at::BOOT) == u64_at(b, rec_at::BOOT)
        && u32_at(a, rec_at::SEQ) == u32_at(b, rec_at::SEQ)
}

/// True when a memory-map entry covers the kept-stop pages in usable RAM (type 0).
pub const fn pstore_entry_usable(entry_type: u64, base: u64, length: u64) -> bool {
    entry_type == 0
        && base <= PSTORE_PHYS
        && PSTORE_PHYS + PSTORE_BYTES <= base.saturating_add(length)
}

/// Inspect a pstore buffer; if magic and `STATE_STOPPED` match, returns the raw record
/// slice, the raw tail slice, and whether the tail's FNV-1a checksum matches.
pub fn pstore_inspect(page: &[u8]) -> Option<(&[u8], &[u8], bool)> {
    if page.len() < PSTORE_BYTES as usize {
        return None;
    }
    let state = u64_at(page, 8);
    if page[..8] != PSTORE_MAGIC || state != STATE_STOPPED {
        return None;
    }
    let tail_sum = u64_at(page, PSTORE_TAIL_SUM_OFF);
    let tail = &page[PSTORE_TAIL_OFF..PSTORE_TAIL_OFF + TAIL_BYTES];
    let rec = &page[PSTORE_RECORD_OFF..PSTORE_RECORD_OFF + RECORD_BYTES];
    Some((rec, tail, fnv1a_64(tail) == tail_sum))
}

/// Clear the pstore pages and write the empty header.
pub fn pstore_clear(page: &mut [u8]) {
    page.fill(0);
    if page.len() >= 16 {
        page[..8].copy_from_slice(&PSTORE_MAGIC);
        page[8..16].copy_from_slice(&STATE_EMPTY.to_le_bytes());
    }
}

/// Write a stopped crash record and log tail with checksum into the pstore pages.
pub fn pstore_write(
    page: &mut [u8],
    record_bytes: &[u8; RECORD_BYTES],
    tail: &[u8; TAIL_BYTES],
) {
    if page.len() < PSTORE_BYTES as usize {
        return;
    }
    page[PSTORE_RECORD_OFF..PSTORE_RECORD_OFF + RECORD_BYTES].copy_from_slice(record_bytes);
    page[PSTORE_TAIL_OFF..PSTORE_TAIL_OFF + TAIL_BYTES].copy_from_slice(tail);
    page[PSTORE_TAIL_SUM_OFF..PSTORE_TAIL_SUM_OFF + 8]
        .copy_from_slice(&fnv1a_64(tail).to_le_bytes());
    page[..8].copy_from_slice(&PSTORE_MAGIC);
    page[8..16].copy_from_slice(&STATE_STOPPED.to_le_bytes());
}

/// Summary of an earlier stop recovered from pstore.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PstoreFound {
    pub boot: u64,
    pub seq: u32,
    pub kind: u8,
    pub tail_ok: bool,
}

/// The last start's stop, if this start found one: its wire record and its log's end.
pub struct EarlierStop {
    record: Option<[u8; RECORD_BYTES]>,
    tail: [u8; TAIL_BYTES],
}

impl EarlierStop {
    pub const fn new() -> Self {
        Self { record: None, tail: [0; TAIL_BYTES] }
    }

    /// Inspect `page`, record any valid earlier stop into `self` and `ring`, and clear `page`.
    pub fn load_from_pstore(&mut self, page: &mut [u8], ring: &mut CrashRing) -> Option<PstoreFound> {
        let found = pstore_inspect(page).and_then(|(rec, tail, tail_ok)| {
            if !wire_record_valid(rec) {
                return None;
            }
            let mut bytes = [0u8; RECORD_BYTES];
            bytes.copy_from_slice(rec);
            mark_wire_earlier(&mut bytes);
            if tail_ok {
                self.tail.copy_from_slice(tail);
            }
            self.record = Some(bytes);
            ring.push(bytes);
            Some(PstoreFound {
                boot: u64_at(&bytes, rec_at::BOOT),
                seq: u32_at(&bytes, rec_at::SEQ),
                kind: bytes[rec_at::KIND],
                tail_ok,
            })
        });
        pstore_clear(page);
        found
    }

    /// Format the earlier stop for the boot screen, if one was recovered.
    pub fn boot_note(
        &self,
        domain_name: impl FnOnce(u32) -> &'static str,
    ) -> Option<(u64, u32, BootNote)> {
        let rec = self.record.as_ref()?;
        let len = u16::from_le_bytes([rec[rec_at::MESSAGE_LEN], rec[rec_at::MESSAGE_LEN + 1]]) as usize;
        let msg = &rec[rec_at::MESSAGE..rec_at::MESSAGE + len.min(rec_at::MESSAGE_BYTES)];
        let uptime_ms = u64_at(rec, rec_at::UPTIME_MS);
        let pd = u32_at(rec, rec_at::PD);
        let note = format_earlier_note(msg, uptime_ms, domain_name(pd), &self.tail);
        Some((u64_at(rec, rec_at::BOOT), u32_at(rec, rec_at::SEQ), note))
    }

    pub fn tail(&self) -> &[u8] {
        &self.tail
    }
}

impl Default for EarlierStop {
    fn default() -> Self {
        Self::new()
    }
}

/// Outcome of adopting an earlier-boot record into the crash ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdoptOutcome {
    Adopted,
    Duplicate,
    Full,
}

/// Fixed-capacity ring buffer of encoded crash records with monotonic sequence numbers.
pub struct CrashRing {
    records: [[u8; RECORD_BYTES]; KERNEL_CAPACITY],
    count: usize,
    next_seq: u32,
}

impl CrashRing {
    pub const fn new() -> Self {
        Self {
            records: [[0; RECORD_BYTES]; KERNEL_CAPACITY],
            count: 0,
            next_seq: 1,
        }
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn next_seq(&mut self) -> u32 {
        let s = self.next_seq;
        self.next_seq += 1;
        s
    }

    pub fn peek_next_seq(&self) -> u32 {
        self.next_seq
    }

    pub fn get(&self, index: usize) -> Option<[u8; RECORD_BYTES]> {
        if index >= self.count {
            return None;
        }
        Some(self.records[index])
    }

    /// Append an encoded record; when full, the oldest record is evicted to make room.
    pub fn push(&mut self, bytes: [u8; RECORD_BYTES]) {
        if self.count == KERNEL_CAPACITY {
            self.records.copy_within(1.., 0);
            self.count -= 1;
        }
        let n = self.count;
        self.records[n] = bytes;
        self.count += 1;
    }

    /// Build, encode, and push a fault record; returns `(seq, kind_u8)`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_fault(
        &mut self,
        boot: u64,
        uptime_ms: u64,
        pd: u32,
        domain_name: &str,
        vector: u64,
        rip: u64,
        addr: u64,
        error: u64,
        what: &str,
    ) -> (u32, u8) {
        let kind = if is_service_pd(pd) { KIND_SERVICE_FAULT } else { KIND_PROGRAM_FAULT };
        let seq = self.next_seq();
        let msg = format_fault_message(domain_name, what, vector, rip, addr);
        let bytes = encode_wire_record(
            boot, seq, kind, 0, pd, vector as u32, rip, addr, error, uptime_ms, domain_name,
            msg.as_bytes(),
        );
        self.push(bytes);
        (seq, kind)
    }

    /// Build, encode, and push a service restart / gave-up record; returns `(seq, kind_u8)`.
    pub fn record_service(
        &mut self,
        boot: u64,
        uptime_ms: u64,
        pd: u32,
        domain_name: &str,
        restarts: u32,
        gave_up: bool,
    ) -> (u32, u8) {
        let kind = if gave_up { KIND_SERVICE_GAVE_UP } else { KIND_SERVICE_RESTART };
        let seq = self.next_seq();
        let msg = format_service_message(domain_name, restarts, gave_up);
        let bytes = encode_wire_record(
            boot, seq, kind, 0, pd, 0, 0, 0, 0, uptime_ms, domain_name, msg.as_bytes(),
        );
        self.push(bytes);
        (seq, kind)
    }

    /// Build, encode, and push a kernel-stop record; returns the encoded 512-byte record.
    pub fn record_kernel_stop(
        &mut self,
        boot: u64,
        uptime_ms: u64,
        core: u32,
        pd: u32,
        message: &[u8],
    ) -> [u8; RECORD_BYTES] {
        let seq = self.peek_next_seq();
        let bytes = encode_wire_record(
            boot, seq, KIND_KERNEL_STOP, 0, pd, core, 0, 0, 0, uptime_ms, "kernel", message,
        );
        self.push(bytes);
        bytes
    }

    /// Prepend an earlier-boot record ahead of this start's records unless it duplicates an
    /// existing event or would encroach on `ADOPT_RESERVE`.
    pub fn adopt(
        &mut self,
        bytes: [u8; RECORD_BYTES],
        is_same: impl Fn(&[u8; RECORD_BYTES]) -> bool,
    ) -> AdoptOutcome {
        if self.records[..self.count].iter().any(is_same) {
            return AdoptOutcome::Duplicate;
        }
        if self.count >= KERNEL_CAPACITY - ADOPT_RESERVE {
            return AdoptOutcome::Full;
        }
        let n = self.count;
        self.records.copy_within(0..n, 1);
        self.records[0] = bytes;
        self.count += 1;
        AdoptOutcome::Adopted
    }

    /// Validate and adopt a wire-encoded earlier-boot record (`OP_ADOPT`).
    pub fn adopt_wire(&mut self, bytes: &[u8; RECORD_BYTES], current_boot: u64) -> u64 {
        if !wire_record_valid(bytes) || u64_at(bytes, rec_at::BOOT) == current_boot {
            return INVALID;
        }
        let mut rec = *bytes;
        mark_wire_earlier(&mut rec);
        match self.adopt(rec, |b| wire_same_event(b, &rec)) {
            AdoptOutcome::Adopted | AdoptOutcome::Duplicate => OK,
            AdoptOutcome::Full => FULL,
        }
    }
}

impl Default for CrashRing {
    fn default() -> Self {
        Self::new()
    }
}

/// Lock-free notification tracker for telling Files when new records enter the ring.
pub struct NotifyTracker {
    added: AtomicU32,
    notified: AtomicU32,
}

impl NotifyTracker {
    pub const fn new() -> Self {
        Self { added: AtomicU32::new(0), notified: AtomicU32::new(0) }
    }

    pub fn record_added(&self) {
        self.added.fetch_add(1, Ordering::Release);
    }

    pub fn pending(&self) -> Option<u32> {
        let added = self.added.load(Ordering::Acquire);
        if added == self.notified.load(Ordering::Relaxed) { None } else { Some(added) }
    }

    pub fn mark_notified(&self, seq: u32) {
        self.notified.store(seq, Ordering::Relaxed);
    }
}

impl Default for NotifyTracker {
    fn default() -> Self {
        Self::new()
    }
}

/// Outcome of polling the test-build crash probe gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeTrigger {
    None,
    Hang,
    Fault,
}

/// Lock-free gate for test-build fault/hang probes.
pub struct ProbeGate {
    armed: AtomicU32,
}

impl ProbeGate {
    pub const fn new() -> Self {
        Self { armed: AtomicU32::new(0) }
    }

    pub fn arm(&self, arg: u32) {
        self.armed.store(arg, Ordering::Release);
    }

    pub fn poll(&self, pd: u32, holding: bool) -> ProbeTrigger {
        let armed = self.armed.load(Ordering::Relaxed);
        if !probe_matches(armed, pd, holding)
            || self.armed.compare_exchange(armed, 0, Ordering::AcqRel, Ordering::Relaxed).is_err()
        {
            return ProbeTrigger::None;
        }
        if armed as u64 & PROBE_HANG != 0 {
            ProbeTrigger::Hang
        } else {
            ProbeTrigger::Fault
        }
    }
}

impl Default for ProbeGate {
    fn default() -> Self {
        Self::new()
    }
}

/// Formatted boot-screen note for an earlier-boot kernel stop.
pub struct BootNote {
    head: TextBuf<160>,
    sub: TextBuf<160>,
    tail_ranges: [(usize, usize); 5],
    tail_count: usize,
}

impl BootNote {
    /// Return the lines to pass to `console::pin_note` along with the active line count.
    pub fn lines<'a>(&'a self, tail: &'a [u8]) -> ([&'a [u8]; 8], usize) {
        let mut out: [&[u8]; 8] = [b""; 8];
        out[0] = self.head.as_bytes();
        out[1] = self.sub.as_bytes();
        out[2] = b"Its last log lines:";
        let mut n = 3;
        for &(start, end) in &self.tail_ranges[..self.tail_count] {
            out[n] = &tail[start..end];
            n += 1;
        }
        (out, n)
    }
}

/// Format the earlier-stop headline, subtitle, and up to 5 trailing log lines.
pub fn format_earlier_note(
    msg: &[u8],
    uptime_ms: u64,
    domain_name: &str,
    tail: &[u8],
) -> BootNote {
    let mut head: TextBuf<160> = TextBuf::new();
    // A panic's message starts with where it was raised; the reason is the line after.
    let mut lines = msg.split(|&c| c == b'\n').filter(|l| !l.is_empty());
    let first = lines.next().unwrap_or(b"?");
    let (reason, place) = match first.strip_prefix(b"panicked at ") {
        Some(place) => (
            lines.next().unwrap_or(b"?"),
            Some(place.strip_suffix(b":").unwrap_or(place)),
        ),
        None => (first, None),
    };
    let _ = write!(
        head,
        "Last time, SexOS stopped: {}",
        core::str::from_utf8(reason).unwrap_or("?")
    );
    if let Some(place) = place {
        let _ = write!(head, " ({})", core::str::from_utf8(place).unwrap_or("?"));
    }
    let mut sub: TextBuf<160> = TextBuf::new();
    let _ = write!(
        sub,
        "After {} s running, in {}. Files keeps the record; type `crashes` in Spindle to see it.",
        uptime_ms / 1000,
        domain_name
    );

    // The log's last lines before the stop.
    let start = tail.iter().position(|&b| b != 0).unwrap_or(tail.len());
    let text = &tail[start..];
    let total = text.split(|&b| b == b'\n').filter(|l| !l.is_empty()).count();
    let skip = total.saturating_sub(5);

    let mut tail_ranges = [(0usize, 0usize); 5];
    let mut tail_count = 0usize;
    let mut seen = 0usize;
    let mut pos = start;
    for chunk in text.split(|&b| b == b'\n') {
        let chunk_start = pos;
        let chunk_end = pos + chunk.len();
        pos = chunk_end + 1;
        if chunk.is_empty() {
            continue;
        }
        if seen >= skip && tail_count < tail_ranges.len() {
            tail_ranges[tail_count] = (chunk_start, chunk_end);
            tail_count += 1;
        }
        seen += 1;
    }

    BootNote { head, sub, tail_ranges, tail_count }
}

/// Format a fault record's diagnostic message.
pub fn format_fault_message(
    domain_name: &str,
    what: &str,
    vector: u64,
    rip: u64,
    addr: u64,
) -> TextBuf<160> {
    let mut m: TextBuf<160> = TextBuf::new();
    let _ = write!(m, "{} faulted: {} at {:#x}", domain_name, what, rip);
    if vector == 14 {
        let _ = write!(m, " touching {:#x}", addr);
    }
    m
}

/// Format a service restart or gave-up diagnostic message.
pub fn format_service_message(
    domain_name: &str,
    restarts: u32,
    gave_up: bool,
) -> TextBuf<160> {
    let mut m: TextBuf<160> = TextBuf::new();
    if gave_up {
        let _ = write!(
            m,
            "{} kept ending ({} restarts) and was left down",
            domain_name, restarts
        );
    } else {
        let _ = write!(m, "{} started again (restart {})", domain_name, restarts);
    }
    m
}

/// True for BOOT service protection domain IDs (`1..=15`).
pub const fn is_service_pd(pd: u32) -> bool {
    pd >= 1 && pd <= 15
}

/// Parse `SEXOS_STOP_RESTART_SECONDS` with default 30 s.
pub fn parse_stop_restart_seconds(raw: Option<&str>) -> u32 {
    match raw {
        Some(v) => v.parse().unwrap_or(30),
        None => 30,
    }
}

/// True when an armed crash probe should fire for `pd` given whether it holds a message.
pub const fn probe_matches(armed: u32, pd: u32, holding: bool) -> bool {
    (armed & 0xff) == pd && (armed <= 0xff || holding)
}

/// Validate `OP_PROBE_FAULT` argument for a non-zero target service.
pub const fn validate_probe_target(
    arg: u64,
    denim_pd: u64,
    probe_busy: u64,
    probe_hang: u64,
) -> bool {
    let pd = arg & 0xff;
    let valid_pd = (pd >= 1 && pd <= 15) || pd == denim_pd;
    let valid_bits = (arg & !(0xff | probe_busy | probe_hang)) == 0;
    valid_pd && valid_bits
}

/// Access check for callers allowed to read crash records and boot logs.
pub const fn may_read_crash_log(
    pd: u32,
    files_pd: u32,
    shell_pd: u32,
    is_spindle: bool,
) -> bool {
    pd == files_pd || pd == shell_pd || is_spindle
}

/// Access check for callers allowed to hot-swap a target domain.
pub const fn may_hotswap(caller: u32, target: u32, shell_pd: u32, is_spindle: bool) -> bool {
    (is_spindle || caller == shell_pd) && target != 0 && caller != target
}

/// Planned staging action for `OP_HOTSWAP` / `OP_HOTSWAP_PART`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HotswapAction {
    /// Copy `len` bytes into staging buffer at `at` (resetting first if `reset`),
    /// then either return `OK` (`commit == false`) or commit (`commit == true`).
    Copy { reset: bool, at: usize, len: usize, commit: bool },
    /// Commit the already-staged buffer without copying new bytes.
    Commit,
    /// Invalid arguments after resetting the stage at offset 0.
    ResetInvalid,
    /// Invalid arguments or staging state without modifying the stage.
    Invalid,
}

/// Validate and plan a hot-swap staging step.
#[allow(clippy::too_many_arguments)]
pub const fn plan_hotswap(
    is_part: bool,
    caller: u32,
    target: u32,
    offset: u64,
    len: usize,
    stage_caller: u32,
    stage_target: u32,
    stage_len: usize,
    max_bytes: usize,
) -> HotswapAction {
    if len != 0 || is_part {
        let at = if is_part { offset as usize } else { 0 };
        let reset = at == 0;
        let (eff_caller, eff_target, eff_len) =
            if reset { (caller, target, 0) } else { (stage_caller, stage_target, stage_len) };
        let end_ok = match at.checked_add(len) {
            Some(end) => end <= max_bytes,
            None => false,
        };
        if len == 0
            || eff_caller != caller
            || eff_target != target
            || eff_len != at
            || !end_ok
        {
            return if reset { HotswapAction::ResetInvalid } else { HotswapAction::Invalid };
        }
        return HotswapAction::Copy { reset, at, len, commit: !is_part };
    }
    if stage_caller != caller || stage_target != target || stage_len == 0 {
        return HotswapAction::Invalid;
    }
    HotswapAction::Commit
}

/// Execute a hot-swap staging step against caller-owned stage metadata and a single buffer
/// callback `on_buf(reset, at, len)` (`len == 0` requests reset-only).
/// Returns `Ok(true)` when the staged image is ready to commit, `Ok(false)` after a part.
#[allow(clippy::too_many_arguments)]
pub fn apply_hotswap_stage(
    is_part: bool,
    caller: u32,
    target: u32,
    offset: u64,
    len: usize,
    stage_caller: &mut u32,
    stage_target: &mut u32,
    stage_len: usize,
    on_buf: impl FnOnce(bool, usize, usize) -> Result<(), u64>,
) -> Result<bool, u64> {
    match plan_hotswap(
        is_part, caller, target, offset, len, *stage_caller, *stage_target, stage_len,
        HOTSWAP_MAX_BYTES,
    ) {
        HotswapAction::Invalid => Err(INVALID),
        HotswapAction::ResetInvalid => {
            *stage_caller = caller;
            *stage_target = target;
            let _ = on_buf(true, 0, 0);
            Err(INVALID)
        }
        HotswapAction::Copy { reset, at, len, commit } => {
            if reset {
                *stage_caller = caller;
                *stage_target = target;
            }
            on_buf(reset, at, len)?;
            Ok(commit)
        }
        HotswapAction::Commit => Ok(true),
    }
}

/// Inputs to the pure `SYS_CRASH_LOG` syscall dispatcher.
#[derive(Clone, Copy, Debug)]
pub struct SyscallInput {
    pub caller: u32,
    pub op: u64,
    pub arg: u64,
    pub buf: u64,
    pub r8: u64,
    pub r10: u64,
    pub probe_enabled: bool,
    pub is_spindle: bool,
    pub denim_pd: u64,
}

/// Register outputs from the pure `SYS_CRASH_LOG` syscall dispatcher.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyscallOutput {
    pub ret: u64,
    pub rsi: u64,
    pub rdx: u64,
}

impl SyscallOutput {
    pub const fn err(ret: u64) -> Self {
        Self { ret, rsi: 0, rdx: 0 }
    }
    pub const fn ok(rsi: u64, rdx: u64) -> Self {
        Self { ret: OK, rsi, rdx }
    }
}

/// Ring-0 host callbacks invoked by `dispatch_syscall`.
pub trait CrashSyscallOps {
    fn boot_id(&self) -> u64;
    fn with_ring<R>(&self, f: impl FnOnce(&mut CrashRing) -> R) -> R;
    fn copy_to_user(&self, dst: u64, valid_len: usize, src: &[u8]) -> bool;
    fn copy_from_user(&self, dst: &mut [u8], src: u64) -> bool;
    fn restarts_or_peer(&self, caller: u32, slot: u64) -> Result<(u64, u64), u64>;
    fn read_log(&self, tail: bool, offset: usize, out: &mut [u8]) -> (usize, usize);
    fn keep(&self, caller: u32, addr: u64, pages: u64) -> bool;
    fn probe_trigger(&self, arg: u64);
    fn hotswap(
        &self,
        is_part: bool,
        caller: u32,
        target: u32,
        offset: u64,
        buf: u64,
        len: usize,
    ) -> Result<Option<u64>, u64>;
}

/// Pure `SYS_CRASH_LOG` policy, validation, and operation dispatcher.
pub fn dispatch_syscall(inp: SyscallInput, host: &impl CrashSyscallOps) -> SyscallOutput {
    let can_read = may_read_crash_log(inp.caller, FILES_PD, SHELL_PD, inp.is_spindle);
    match inp.op {
        OP_STATUS => {
            if !can_read {
                return SyscallOutput::err(DENIED);
            }
            SyscallOutput::ok(host.with_ring(|r| r.count()) as u64, host.boot_id())
        }
        OP_READ => {
            if !can_read {
                return SyscallOutput::err(DENIED);
            }
            let Some(rec) = host.with_ring(|r| r.get(inp.arg as usize)) else {
                return if host.copy_to_user(inp.buf, RECORD_BYTES, &[]) {
                    SyscallOutput::err(NOT_FOUND)
                } else {
                    SyscallOutput::err(INVALID)
                };
            };
            if !host.copy_to_user(inp.buf, RECORD_BYTES, &rec) {
                return SyscallOutput::err(INVALID);
            }
            SyscallOutput::ok(0, 0)
        }
        OP_ADOPT => {
            if inp.caller != FILES_PD {
                return SyscallOutput::err(DENIED);
            }
            let mut bytes = [0u8; RECORD_BYTES];
            if !host.copy_from_user(&mut bytes, inp.buf) {
                return SyscallOutput::err(INVALID);
            }
            let boot = host.boot_id();
            SyscallOutput::err(host.with_ring(|r| r.adopt_wire(&bytes, boot)))
        }
        OP_RESTARTS => {
            if inp.arg != 0 && inp.buf != 0 {
                return SyscallOutput::err(INVALID);
            }
            match host.restarts_or_peer(inp.caller, inp.arg) {
                Ok((rsi, rdx)) => SyscallOutput::ok(rsi, rdx),
                Err(e) => SyscallOutput::err(e),
            }
        }
        OP_LOG_HEAD | OP_LOG_TAIL => {
            if !can_read {
                return SyscallOutput::err(DENIED);
            }
            let mut chunk = [0u8; LOG_CHUNK];
            let (n, total) = host.read_log(inp.op == OP_LOG_TAIL, inp.arg as usize, &mut chunk);
            if !host.copy_to_user(inp.buf, LOG_CHUNK, &chunk[..n]) {
                return SyscallOutput::err(INVALID);
            }
            SyscallOutput::ok(n as u64, total as u64)
        }
        OP_KEEP => {
            SyscallOutput::err(if host.keep(inp.caller, inp.arg, inp.buf) { OK } else { INVALID })
        }
        OP_PROBE_FAULT => {
            if !inp.probe_enabled || !inp.is_spindle {
                return SyscallOutput::err(DENIED);
            }
            if inp.arg != 0 && !validate_probe_target(inp.arg, inp.denim_pd, PROBE_BUSY, PROBE_HANG) {
                return SyscallOutput::err(INVALID);
            }
            host.probe_trigger(inp.arg);
            SyscallOutput::ok(0, 0)
        }
        OP_HOTSWAP | OP_HOTSWAP_PART => {
            let (Ok(target), Ok(len)) = (u32::try_from(inp.arg), usize::try_from(inp.r10)) else {
                return SyscallOutput::err(INVALID);
            };
            if !may_hotswap(inp.caller, target, SHELL_PD, inp.is_spindle) {
                return SyscallOutput::err(DENIED);
            }
            match host.hotswap(inp.op == OP_HOTSWAP_PART, inp.caller, target, inp.r8, inp.buf, len) {
                Ok(entry) => SyscallOutput::ok(entry.unwrap_or(0), 0),
                Err(e) => SyscallOutput::err(e),
            }
        }
        _ => SyscallOutput::err(INVALID),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::RefCell;

    #[test]
    fn fnv1a_is_deterministic_and_sensitive() {
        let a = fnv1a_64(b"hello world");
        let b = fnv1a_64(b"hello world");
        let c = fnv1a_64(b"hello worle");
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(mix_boot_id(0, None), 1);
        assert_eq!(mix_boot_id(0x10, Some(0x04)), 0x15);
    }

    #[test]
    fn pstore_round_trip_and_earlier_stop_recovery() {
        let mut page = [0u8; PSTORE_BYTES as usize];
        assert!(pstore_inspect(&page).is_none());

        let mut ring = CrashRing::new();
        let rec = ring.record_kernel_stop(
            0xbeef_0001,
            42_000,
            2,
            0,
            b"panicked at kernel/src/x.rs:9:\nboom",
        );
        assert!(wire_record_valid(&rec));
        let mut tail = [0u8; TAIL_BYTES];
        let log = b"a\nb\nc\n";
        tail[TAIL_BYTES - log.len()..].copy_from_slice(log);

        pstore_write(&mut page, &rec, &tail);
        let (_, _, tail_ok) = pstore_inspect(&page).expect("stopped pstore");
        assert!(tail_ok);

        let mut earlier = EarlierStop::new();
        let mut next_ring = CrashRing::new();
        let found = earlier.load_from_pstore(&mut page, &mut next_ring).expect("recovered");
        assert_eq!(found, PstoreFound { boot: 0xbeef_0001, seq: 1, kind: KIND_KERNEL_STOP, tail_ok: true });
        assert_eq!(next_ring.count(), 1);
        assert!(pstore_inspect(&page).is_none());

        let (boot, seq, note) = earlier.boot_note(|_| "kernel").expect("boot note");
        assert_eq!((boot, seq), (0xbeef_0001, 1));
        let (lines, n) = note.lines(earlier.tail());
        assert_eq!(n, 6);
        assert_eq!(lines[0], b"Last time, SexOS stopped: boom (kernel/src/x.rs:9)");
        assert_eq!(lines[3], b"a");
        assert_eq!(lines[5], b"c");
    }

    #[test]
    fn pstore_corrupted_tail_still_recovers_record() {
        let mut page = [0u8; PSTORE_BYTES as usize];
        let rec = encode_wire_record(7, 1, KIND_KERNEL_STOP, 0, 0, 0, 0, 0, 0, 1000, "kernel", b"halt");
        let tail = [b'x'; TAIL_BYTES];
        pstore_write(&mut page, &rec, &tail);
        page[PSTORE_TAIL_OFF + 3] ^= 1;
        let (_, _, tail_ok) = pstore_inspect(&page).expect("still stopped");
        assert!(!tail_ok);
    }

    #[test]
    fn pstore_entry_usable_bounds() {
        assert!(pstore_entry_usable(0, PSTORE_PHYS, PSTORE_BYTES));
        assert!(pstore_entry_usable(0, 0x0100_0000, 0x0400_0000));
        assert!(!pstore_entry_usable(1, PSTORE_PHYS, PSTORE_BYTES));
        assert!(!pstore_entry_usable(0, PSTORE_PHYS + 1, PSTORE_BYTES));
        assert!(!pstore_entry_usable(0, PSTORE_PHYS, PSTORE_BYTES - 1));
    }

    #[test]
    fn crash_ring_push_eviction_and_record_builders() {
        let mut ring = CrashRing::new();
        assert_eq!(ring.record_fault(99, 500, 11, "Files", 14, 0x1000, 0xdead, 2, "page fault"), (1, KIND_SERVICE_FAULT));
        assert_eq!(ring.record_fault(99, 600, 42, "program", 13, 0x2000, 0, 0, "gp"), (2, KIND_PROGRAM_FAULT));
        assert_eq!(ring.record_service(99, 700, 2, "Drive", 1, false), (3, KIND_SERVICE_RESTART));
        assert_eq!(ring.record_service(99, 800, 2, "Drive", 5, true), (4, KIND_SERVICE_GAVE_UP));
        assert!(wire_record_valid(&ring.get(0).unwrap()));
        assert!(wire_record_valid(&ring.get(3).unwrap()));

        for i in 0..(KERNEL_CAPACITY + 3) {
            let mut rec = [0u8; RECORD_BYTES];
            rec[0] = i as u8;
            ring.push(rec);
        }
        assert_eq!(ring.count(), KERNEL_CAPACITY);
        assert_eq!(ring.get(0).unwrap()[0], 3);
        assert!(ring.get(KERNEL_CAPACITY).is_none());
    }

    #[test]
    fn crash_ring_adopt_wire_validates_dedups_and_respects_reserve() {
        let mut ring = CrashRing::new();
        let current_boot = 0xaaaa_0001;
        ring.record_service(current_boot, 100, 11, "Files", 1, false);

        // Same boot is rejected.
        let same_boot = encode_wire_record(current_boot, 9, KIND_SERVICE_RESTART, 0, 11, 0, 0, 0, 0, 10, "Files", b"x");
        assert_eq!(ring.adopt_wire(&same_boot, current_boot), INVALID);

        // Earlier boot is adopted in front and deduplicated on repeat.
        let earlier = encode_wire_record(0xbbbb_0001, 1, KIND_KERNEL_STOP, 0, 0, 0, 0, 0, 0, 10, "kernel", b"old");
        assert_eq!(ring.adopt_wire(&earlier, current_boot), OK);
        assert_eq!(ring.count(), 2);
        assert_eq!(ring.adopt_wire(&earlier, current_boot), OK);
        assert_eq!(ring.count(), 2);

        // Fill up to KERNEL_CAPACITY - ADOPT_RESERVE.
        for seq in 2..(KERNEL_CAPACITY - ADOPT_RESERVE) as u32 {
            let r = encode_wire_record(0xbbbb_0001, seq, KIND_SERVICE_FAULT, 0, 2, 14, 0, 0, 0, 10, "Drive", b"f");
            assert_eq!(ring.adopt_wire(&r, current_boot), OK);
        }
        assert_eq!(ring.count(), KERNEL_CAPACITY - ADOPT_RESERVE);
        let extra = encode_wire_record(0xbbbb_0001, 999, KIND_SERVICE_FAULT, 0, 2, 14, 0, 0, 0, 10, "Drive", b"f");
        assert_eq!(ring.adopt_wire(&extra, current_boot), FULL);
    }

    #[test]
    fn format_earlier_note_parses_panic_and_last_five_tail_lines() {
        let msg = b"panicked at kernel/src/main.rs:42:\nassertion failed: x == y\nextra";
        let mut tail = [0u8; 256];
        let log = b"l1\nl2\n\nl3\nl4\nl5\nl6\nl7\n";
        let off = tail.len() - log.len();
        tail[off..].copy_from_slice(log);

        let note = format_earlier_note(msg, 12_500, "kernel", &tail);
        let (lines, n) = note.lines(&tail);
        assert_eq!(n, 8);
        assert_eq!(
            lines[0],
            b"Last time, SexOS stopped: assertion failed: x == y (kernel/src/main.rs:42)"
        );
        assert_eq!(
            lines[1],
            b"After 12 s running, in kernel. Files keeps the record; type `crashes` in Spindle to see it."
        );
        assert_eq!(lines[2], b"Its last log lines:");
        assert_eq!(lines[3], b"l3");
        assert_eq!(lines[7], b"l7");
    }

    #[test]
    fn format_fault_and_service_messages() {
        let pf = format_fault_message("files", "page fault", 14, 0x1000, 0xdead);
        assert_eq!(pf.as_bytes(), b"files faulted: page fault at 0x1000 touching 0xdead");

        let gp = format_fault_message("shell", "general protection", 13, 0x2000, 0);
        assert_eq!(gp.as_bytes(), b"shell faulted: general protection at 0x2000");

        let restart = format_service_message("drive", 2, false);
        assert_eq!(restart.as_bytes(), b"drive started again (restart 2)");

        let gave_up = format_service_message("drive", 5, true);
        assert_eq!(gave_up.as_bytes(), b"drive kept ending (5 restarts) and was left down");
    }

    #[test]
    fn probe_gate_and_notify_tracker() {
        assert_eq!(parse_stop_restart_seconds(None), 30);
        assert_eq!(parse_stop_restart_seconds(Some("7")), 7);
        assert_eq!(parse_stop_restart_seconds(Some("bad")), 30);

        let gate = ProbeGate::new();
        assert_eq!(gate.poll(5, false), ProbeTrigger::None);
        gate.arm(5 | PROBE_BUSY as u32);
        assert_eq!(gate.poll(5, false), ProbeTrigger::None);
        assert_eq!(gate.poll(5, true), ProbeTrigger::Fault);
        assert_eq!(gate.poll(5, true), ProbeTrigger::None);

        gate.arm(7 | PROBE_HANG as u32);
        assert_eq!(gate.poll(7, true), ProbeTrigger::Hang);

        let notify = NotifyTracker::new();
        assert_eq!(notify.pending(), None);
        notify.record_added();
        assert_eq!(notify.pending(), Some(1));
        notify.mark_notified(1);
        assert_eq!(notify.pending(), None);
    }

    #[test]
    fn hotswap_and_access_policy() {
        assert!(may_read_crash_log(11, FILES_PD, SHELL_PD, false));
        assert!(may_read_crash_log(3, FILES_PD, SHELL_PD, false));
        assert!(may_read_crash_log(99, FILES_PD, SHELL_PD, true));
        assert!(!may_read_crash_log(99, FILES_PD, SHELL_PD, false));

        assert!(may_hotswap(3, 11, SHELL_PD, false));
        assert!(may_hotswap(50, 11, SHELL_PD, true));
        assert!(!may_hotswap(3, 3, SHELL_PD, false));
        assert!(!may_hotswap(3, 0, SHELL_PD, false));
        assert!(!may_hotswap(99, 11, SHELL_PD, false));

        assert_eq!(
            plan_hotswap(false, 3, 11, 0, 1024, 0, 0, 0, 4096),
            HotswapAction::Copy { reset: true, at: 0, len: 1024, commit: true }
        );
        assert_eq!(
            plan_hotswap(true, 3, 11, 0, 1024, 9, 9, 50, 4096),
            HotswapAction::Copy { reset: true, at: 0, len: 1024, commit: false }
        );
        assert_eq!(
            plan_hotswap(true, 3, 11, 1024, 512, 3, 11, 1024, 4096),
            HotswapAction::Copy { reset: false, at: 1024, len: 512, commit: false }
        );
        assert_eq!(
            plan_hotswap(false, 3, 11, 0, 0, 3, 11, 1536, 4096),
            HotswapAction::Commit
        );
        assert_eq!(
            plan_hotswap(true, 3, 11, 500, 512, 3, 11, 1024, 4096),
            HotswapAction::Invalid
        );
        assert_eq!(
            plan_hotswap(true, 3, 11, 0, 0, 3, 11, 1024, 4096),
            HotswapAction::ResetInvalid
        );
    }

    struct MockHost {
        ring: RefCell<CrashRing>,
        user_buf: RefCell<[u8; LOG_CHUNK]>,
        armed: RefCell<Option<u64>>,
        user_valid: bool,
    }

    impl CrashSyscallOps for MockHost {
        fn boot_id(&self) -> u64 { 0x1234_5679 }
        fn with_ring<R>(&self, f: impl FnOnce(&mut CrashRing) -> R) -> R {
            f(&mut self.ring.borrow_mut())
        }
        fn copy_to_user(&self, _dst: u64, _valid_len: usize, src: &[u8]) -> bool {
            if !self.user_valid {
                return false;
            }
            self.user_buf.borrow_mut()[..src.len()].copy_from_slice(src);
            true
        }
        fn copy_from_user(&self, dst: &mut [u8], _src: u64) -> bool {
            if !self.user_valid {
                return false;
            }
            dst.copy_from_slice(&self.user_buf.borrow()[..dst.len()]);
            true
        }
        fn restarts_or_peer(&self, _caller: u32, slot: u64) -> Result<(u64, u64), u64> {
            Ok(if slot == 0 { (4, 0) } else { (2, 1) })
        }
        fn read_log(&self, _tail: bool, _offset: usize, out: &mut [u8]) -> (usize, usize) {
            out[..4].copy_from_slice(b"boot");
            (4, 100)
        }
        fn keep(&self, _caller: u32, addr: u64, _pages: u64) -> bool { addr != 0 }
        fn probe_trigger(&self, arg: u64) { *self.armed.borrow_mut() = Some(arg); }
        fn hotswap(&self, is_part: bool, _c: u32, _t: u32, _o: u64, _b: u64, _l: usize) -> Result<Option<u64>, u64> {
            Ok(if is_part { None } else { Some(0x40_0000) })
        }
    }

    #[test]
    fn dispatch_syscall_enforces_permissions_and_routes_ops() {
        let earlier = encode_wire_record(0x9999, 1, KIND_KERNEL_STOP, 0, 0, 0, 0, 0, 0, 10, "kernel", b"old");
        let mut buf = [0u8; LOG_CHUNK];
        buf[..RECORD_BYTES].copy_from_slice(&earlier);
        let host = MockHost {
            ring: RefCell::new(CrashRing::new()),
            user_buf: RefCell::new(buf),
            armed: RefCell::new(None),
            user_valid: true,
        };
        let base = SyscallInput {
            caller: 99,
            op: OP_STATUS,
            arg: 0,
            buf: 0x1000,
            r8: 0,
            r10: 0,
            probe_enabled: true,
            is_spindle: false,
            denim_pd: 20,
        };
        assert_eq!(dispatch_syscall(base, &host), SyscallOutput::err(DENIED));
        assert_eq!(
            dispatch_syscall(SyscallInput { caller: FILES_PD, ..base }, &host),
            SyscallOutput::ok(0, 0x1234_5679)
        );
        assert_eq!(
            dispatch_syscall(SyscallInput { caller: FILES_PD, op: OP_ADOPT, ..base }, &host),
            SyscallOutput::err(OK)
        );
        assert_eq!(
            dispatch_syscall(SyscallInput { caller: SHELL_PD, op: OP_READ, arg: 0, ..base }, &host),
            SyscallOutput::ok(0, 0)
        );
        assert_eq!(
            dispatch_syscall(SyscallInput { caller: SHELL_PD, op: OP_LOG_HEAD, ..base }, &host),
            SyscallOutput::ok(4, 100)
        );
        assert_eq!(
            dispatch_syscall(SyscallInput { op: OP_RESTARTS, arg: 0, ..base }, &host),
            SyscallOutput::ok(4, 0)
        );
        assert_eq!(
            dispatch_syscall(SyscallInput { op: OP_RESTARTS, arg: 1, buf: 0, ..base }, &host),
            SyscallOutput::ok(2, 1)
        );
        assert_eq!(
            dispatch_syscall(SyscallInput { is_spindle: true, op: OP_PROBE_FAULT, arg: 11, ..base }, &host),
            SyscallOutput::ok(0, 0)
        );
        assert_eq!(*host.armed.borrow(), Some(11));
        assert_eq!(
            dispatch_syscall(SyscallInput { caller: SHELL_PD, op: OP_HOTSWAP, arg: 11, r10: 64, ..base }, &host),
            SyscallOutput::ok(0x40_0000, 0)
        );
        assert_eq!(
            dispatch_syscall(SyscallInput { op: 999, ..base }, &host),
            SyscallOutput::err(INVALID)
        );
    }
}
