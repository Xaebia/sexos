// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! FRX1: a bounded, checksummed journal of the values a deterministic run
//! consumes from outside itself.
//!
//! This is a host prototype, not a kernel facility and not a claim of
//! whole-machine determinism. It has three pieces:
//!
//! * [`Ring`] — a fixed-capacity record ring that assigns an ordinal to every
//!   event, overwrites the oldest event when full, and reports how many
//!   ordinals were lost from the front. It never reuses an ordinal.
//! * [`Trace`] — the canonical FRX1 bytes: a 64-byte header and 56-byte
//!   records, little-endian, each with an FNV-1a-64 checksum. The writer
//!   ([`Ring::encode_into`]) and the parser ([`Trace::parse`]) are total over
//!   all byte strings: every malformed input has an explicit `Error`.
//! * [`Replay`] — a strict cursor. A replay must ask for the next record's
//!   exact `(anchor, kind, source)` triple; a missing record, a changed anchor,
//!   kind or source, a mark digest mismatch, or an unconsumed record at the end
//!   all fail at the first differing index.
//!
//! A record is an *input*, not an execution trace: when replaying, the same
//! code runs again and the recorded values are fed back at the same anchors.
//! An anchor is the deterministic point in the program where the value was
//! consumed (the host model uses its step number). Replay refuses a trace whose
//! prefix was lost ([`Error::PrefixLost`]): continuing one would need a state
//! checkpoint, which this slice deliberately does not have.
//!
//! The record shape mirrors what SexOS already uses for crash records:
//! little-endian fields and the FNV-1a-64 checksum of
//! `crates/sex-pdx/src/crash_log.rs`. FNV is a corruption check, not
//! authentication.

#![no_std]

pub mod tsc_trap;

use core::convert::TryFrom;
use core::fmt;

/// File magic. The version is also a separate field; both are checked.
pub const MAGIC: [u8; 8] = *b"SEXFRC01";
/// The only format version this module writes or reads.
pub const VERSION: u16 = 1;
/// Bytes at the start of every trace.
pub const HEADER_BYTES: usize = 64;
/// Bytes per record on disk.
pub const RECORD_BYTES: usize = 56;
/// Header flag: the ring overwrote at least one earlier record.
pub const FLAG_PREFIX_LOST: u16 = 1;
/// A 4 KiB page fits one header and 72 records exactly: 64 + 72 * 56 = 4096.
pub const PAGE_RECORDS: usize = 72;

/// What a recorded value is. These are the first inputs the design calls out;
/// a live recorder would extend the list only through a version bump.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    /// A monotonic/wall clock reading returned to a consumer.
    ClockRead = 1,
    /// A scheduler or timer tick value.
    TimerTick = 2,
    /// A random word (RDSEED/RDRAND or a seeded PRNG).
    Entropy = 3,
    /// Delivered interrupt: vector/device in `a`.
    Irq = 4,
    /// Device completion status.
    DeviceCompletion = 5,
    /// A cross-domain delivery chosen by the scheduler.
    IpcDelivery = 6,
    /// A scheduling decision, e.g. the task run next.
    Reschedule = 7,
    /// A recorded assertion: `a` = mark id, `b` = state digest.
    Mark = 8,
    /// A recorded fault: `a` = status seen, `b` = state digest.
    Fault = 9,
}

impl Kind {
    /// The wire value, or `None` for an unknown kind.
    pub fn from_u8(value: u8) -> Option<Kind> {
        Some(match value {
            1 => Kind::ClockRead,
            2 => Kind::TimerTick,
            3 => Kind::Entropy,
            4 => Kind::Irq,
            5 => Kind::DeviceCompletion,
            6 => Kind::IpcDelivery,
            7 => Kind::Reschedule,
            8 => Kind::Mark,
            9 => Kind::Fault,
            _ => return None,
        })
    }

    /// The wire value of a known kind.
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Every way FRX1 bytes, a record, a ring, or a replay can fail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// `encode_into` was given a smaller buffer than the trace needs.
    BufferTooSmall { need: usize, have: usize },
    /// A slice ended before the header or record it was supposed to hold.
    Truncated { need: usize, have: usize },
    BadMagic,
    BadVersion(u16),
    BadHeaderBytes(u16),
    BadRecordBytes(u16),
    UnknownFlags(u16),
    HeaderChecksum,
    HeaderReserved,
    FlagInconsistent,
    LengthMismatch { expected: usize, actual: usize },
    RecordChecksum { index: usize },
    RecordReserved { index: usize },
    BadKind { index: usize, value: u8 },
    Ordinal { index: usize, expected: u64, got: u64 },
    BodyChecksum,
    RecordOutOfRange { index: usize, count: usize },
    PrefixLost { first_ordinal: u64 },
    Missing { index: usize, anchor: u64, kind: Kind },
    Anchor { index: usize, recorded: u64, requested: u64 },
    KindMismatch { index: usize, recorded: Kind, requested: Kind },
    SourceMismatch { index: usize, recorded: u16, requested: u16 },
    MarkIdentity { index: usize, recorded: u64, expected: u64 },
    MarkDigest { index: usize, id: u64, recorded: u64, computed: u64 },
    NoteMismatch { index: usize, kind: Kind, recorded: u64, expected: u64 },
    Unconsumed { index: usize, anchor: u64, kind: Kind },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl core::error::Error for Error {}

/// FNV-1a-64, the checksum SexOS crash records use.
pub fn fnv64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < bytes.len() {
        hash = (hash ^ bytes[i] as u64).wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    hash
}

fn put_u16(out: &mut [u8], at: usize, value: u16) {
    out[at..at + 2].copy_from_slice(&value.to_le_bytes());
}
fn put_u64(out: &mut [u8], at: usize, value: u64) {
    out[at..at + 8].copy_from_slice(&value.to_le_bytes());
}
fn get_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}
fn get_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}
fn get_u64(bytes: &[u8], at: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(b)
}

/// One journal record.
///
/// On wire (56 bytes): ordinal u64 @0, anchor u64 @8, kind u8 @16, reserved
/// u8 @17 (=0), source u16 @18, reserved u32 @20 (=0), a u64 @24, b u64 @32,
/// c u64 @40, FNV-1a-64 of bytes 0..48 @48.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record {
    /// Assigned by the ring; never reused.
    pub ordinal: u64,
    /// Deterministic point at which the value was consumed.
    pub anchor: u64,
    pub kind: Kind,
    /// Recorded locus: core id, domain id, or recorder-chosen label.
    pub source: u16,
    pub a: u64,
    pub b: u64,
    pub c: u64,
}

impl Record {
    /// A zero record, used only to initialize ring slots.
    pub const EMPTY: Record = Record {
        ordinal: 0,
        anchor: 0,
        kind: Kind::ClockRead,
        source: 0,
        a: 0,
        b: 0,
        c: 0,
    };

    /// The canonical 56 bytes of this record.
    pub fn encode(&self) -> [u8; RECORD_BYTES] {
        let mut out = [0u8; RECORD_BYTES];
        put_u64(&mut out, 0, self.ordinal);
        put_u64(&mut out, 8, self.anchor);
        out[16] = self.kind.as_u8();
        put_u16(&mut out, 18, self.source);
        put_u64(&mut out, 24, self.a);
        put_u64(&mut out, 32, self.b);
        put_u64(&mut out, 40, self.c);
        let sum = fnv64(&out[..48]);
        put_u64(&mut out, 48, sum);
        out
    }

    fn decode_at(bytes: &[u8], index: usize) -> Result<Record, Error> {
        if bytes.len() < RECORD_BYTES {
            return Err(Error::Truncated { need: RECORD_BYTES, have: bytes.len() });
        }
        if get_u64(bytes, 48) != fnv64(&bytes[..48]) {
            return Err(Error::RecordChecksum { index });
        }
        if bytes[17] != 0 || get_u32(bytes, 20) != 0 {
            return Err(Error::RecordReserved { index });
        }
        let kind = Kind::from_u8(bytes[16]).ok_or(Error::BadKind { index, value: bytes[16] })?;
        Ok(Record {
            ordinal: get_u64(bytes, 0),
            anchor: get_u64(bytes, 8),
            kind,
            source: get_u16(bytes, 18),
            a: get_u64(bytes, 24),
            b: get_u64(bytes, 32),
            c: get_u64(bytes, 40),
        })
    }
}

/// Fixed-capacity record ring. Ordinals start at zero and only go up. Once the
/// ring is full a push overwrites the oldest slot; the evicted ordinal is gone
/// for good, so later reads start at `first_ordinal()`, never at zero.
pub struct Ring<const CAP: usize> {
    slots: [Record; CAP],
    next: u64,
    retained: usize,
}

impl<const CAP: usize> Ring<CAP> {
    /// An empty ring. `CAP` must be non-zero.
    pub const fn new() -> Self {
        assert!(CAP > 0, "FRX1 ring capacity must be non-zero");
        Self { slots: [Record::EMPTY; CAP], next: 0, retained: 0 }
    }

    /// Append one record and return its ordinal. A full ring overwrites its
    /// oldest slot; the returned ordinal is never reused.
    pub fn push(&mut self, anchor: u64, kind: Kind, source: u16, a: u64, b: u64, c: u64) -> u64 {
        assert!(self.next != u64::MAX, "FRX1 ordinal exhausted");
        let ordinal = self.next;
        let slot = (ordinal % CAP as u64) as usize;
        self.slots[slot] = Record { ordinal, anchor, kind, source, a, b, c };
        self.next = ordinal + 1;
        if self.retained < CAP {
            self.retained += 1;
        }
        ordinal
    }

    /// Records retained now (never more than `CAP`).
    pub const fn len(&self) -> usize {
        self.retained
    }

    /// True when no record has been pushed yet.
    pub const fn is_empty(&self) -> bool {
        self.retained == 0
    }

    /// The ordinal the next push will assign.
    pub const fn next_ordinal(&self) -> u64 {
        self.next
    }

    /// The oldest retained ordinal. Zero unless the ring has wrapped.
    pub const fn first_ordinal(&self) -> u64 {
        self.next - self.retained as u64
    }

    /// How many ordinals at the front were overwritten and are no longer here.
    pub const fn omitted_prefix(&self) -> u64 {
        self.first_ordinal()
    }

    /// The `index`-th retained record, oldest first.
    pub fn get(&self, index: usize) -> Option<Record> {
        if index >= self.retained {
            return None;
        }
        let ordinal = self.first_ordinal() + index as u64;
        Some(self.slots[(ordinal % CAP as u64) as usize])
    }

    /// Write a complete FRX1 trace (header + retained records) into `out` and
    /// return the number of bytes written. The prefix-lost flag is derived
    /// from `first_ordinal`: a non-zero start is never silently treated as 0.
    pub fn encode_into(&self, boot_id: u64, out: &mut [u8]) -> Result<usize, Error> {
        let count = self.retained;
        let body = count.checked_mul(RECORD_BYTES).ok_or(Error::LengthMismatch {
            expected: usize::MAX,
            actual: out.len(),
        })?;
        let need = HEADER_BYTES.checked_add(body).ok_or(Error::LengthMismatch {
            expected: usize::MAX,
            actual: out.len(),
        })?;
        if out.len() < need {
            return Err(Error::BufferTooSmall { need, have: out.len() });
        }
        let out = &mut out[..need];
        out.fill(0);
        out[..8].copy_from_slice(&MAGIC);
        let first = self.first_ordinal();
        let flags = if first != 0 { FLAG_PREFIX_LOST } else { 0 };
        put_u16(out, 8, VERSION);
        put_u16(out, 10, HEADER_BYTES as u16);
        put_u16(out, 12, RECORD_BYTES as u16);
        put_u16(out, 14, flags);
        put_u64(out, 16, boot_id);
        put_u64(out, 24, first);
        put_u64(out, 32, count as u64);
        for index in 0..count {
            let record = self.get(index).ok_or(Error::RecordOutOfRange { index, count })?;
            let at = HEADER_BYTES + index * RECORD_BYTES;
            out[at..at + RECORD_BYTES].copy_from_slice(&record.encode());
        }
        let body_sum = fnv64(&out[HEADER_BYTES..need]);
        put_u64(out, 48, body_sum);
        let header_sum = fnv64(&out[..56]);
        put_u64(out, 56, header_sum);
        Ok(need)
    }
}

/// The checked fields of a trace header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    /// `FLAG_PREFIX_LOST` or zero.
    pub flags: u16,
    /// Recorded boot identity; metadata only, never part of replay matching.
    pub boot_id: u64,
    /// Ordinal of the first record in this trace.
    pub first_ordinal: u64,
    /// Number of records in this trace.
    pub record_count: u64,
}

impl Header {
    /// True when records before `first_ordinal` were lost to ring overwrite.
    pub const fn prefix_lost(&self) -> bool {
        self.flags & FLAG_PREFIX_LOST != 0
    }
}

/// A validated FRX1 byte slice.
///
/// On wire (64 bytes): magic @0, version u16 @8, header bytes u16 @10, record
/// bytes u16 @12, flags u16 @14, boot id u64 @16, first ordinal u64 @24,
/// record count u64 @32, reserved u64 @40 (=0), FNV-1a-64 of the records @48,
/// FNV-1a-64 of header bytes 0..56 @56.
#[derive(Clone, Copy)]
pub struct Trace<'a> {
    header: Header,
    bytes: &'a [u8],
}

impl<'a> Trace<'a> {
    /// Validate every header field, every record checksum, ordinal continuity,
    /// and the body checksum. Any failure is an explicit `Error`.
    pub fn parse(bytes: &'a [u8]) -> Result<Trace<'a>, Error> {
        if bytes.len() < HEADER_BYTES {
            return Err(Error::Truncated { need: HEADER_BYTES, have: bytes.len() });
        }
        if bytes[..8] != MAGIC {
            return Err(Error::BadMagic);
        }
        let version = get_u16(bytes, 8);
        if version != VERSION {
            return Err(Error::BadVersion(version));
        }
        let header_bytes = get_u16(bytes, 10) as usize;
        if header_bytes != HEADER_BYTES {
            return Err(Error::BadHeaderBytes(header_bytes as u16));
        }
        let record_bytes = get_u16(bytes, 12) as usize;
        if record_bytes != RECORD_BYTES {
            return Err(Error::BadRecordBytes(record_bytes as u16));
        }
        let flags = get_u16(bytes, 14);
        if flags & !FLAG_PREFIX_LOST != 0 {
            return Err(Error::UnknownFlags(flags));
        }
        if get_u64(bytes, 56) != fnv64(&bytes[..56]) {
            return Err(Error::HeaderChecksum);
        }
        if get_u64(bytes, 40) != 0 {
            return Err(Error::HeaderReserved);
        }
        let boot_id = get_u64(bytes, 16);
        let first_ordinal = get_u64(bytes, 24);
        let record_count = get_u64(bytes, 32);
        if (flags & FLAG_PREFIX_LOST != 0) != (first_ordinal != 0) {
            return Err(Error::FlagInconsistent);
        }
        let count = usize::try_from(record_count).map_err(|_| Error::LengthMismatch {
            expected: usize::MAX,
            actual: bytes.len(),
        })?;
        let body = count.checked_mul(RECORD_BYTES).ok_or(Error::LengthMismatch {
            expected: usize::MAX,
            actual: bytes.len(),
        })?;
        let expected = HEADER_BYTES.checked_add(body).ok_or(Error::LengthMismatch {
            expected: usize::MAX,
            actual: bytes.len(),
        })?;
        if bytes.len() != expected {
            return Err(Error::LengthMismatch { expected, actual: bytes.len() });
        }
        for index in 0..count {
            let at = HEADER_BYTES + index * RECORD_BYTES;
            let record = Record::decode_at(&bytes[at..at + RECORD_BYTES], index)?;
            let want = first_ordinal.checked_add(index as u64).ok_or(Error::Ordinal {
                index,
                expected: u64::MAX,
                got: record.ordinal,
            })?;
            if record.ordinal != want {
                return Err(Error::Ordinal { index, expected: want, got: record.ordinal });
            }
        }
        if get_u64(bytes, 48) != fnv64(&bytes[HEADER_BYTES..]) {
            return Err(Error::BodyChecksum);
        }
        Ok(Trace {
            header: Header { flags, boot_id, first_ordinal, record_count },
            bytes,
        })
    }

    pub const fn header(&self) -> Header {
        self.header
    }

    pub const fn boot_id(&self) -> u64 {
        self.header.boot_id
    }

    pub const fn first_ordinal(&self) -> u64 {
        self.header.first_ordinal
    }

    pub const fn prefix_lost(&self) -> bool {
        self.header.prefix_lost()
    }

    pub const fn len(&self) -> usize {
        self.header.record_count as usize
    }

    pub const fn is_empty(&self) -> bool {
        self.header.record_count == 0
    }

    /// The `index`-th record in trace order.
    pub fn record(&self, index: usize) -> Result<Record, Error> {
        let count = self.len();
        if index >= count {
            return Err(Error::RecordOutOfRange { index, count });
        }
        let at = HEADER_BYTES + index * RECORD_BYTES;
        Record::decode_at(&self.bytes[at..at + RECORD_BYTES], index)
    }
}

/// A strict replay cursor over a complete (not prefix-lost) trace.
///
/// `take` is for consumed inputs and `mark` for a recorded digest. A trace with
/// a lost prefix is refused: resuming it needs a state checkpoint, which is out
/// of scope for this slice. `finish` reports the first unconsumed record.
pub struct Replay<'a> {
    trace: Trace<'a>,
    index: usize,
}

impl<'a> Replay<'a> {
    /// Start a replay at the first record. Refuses a trace that does not start
    /// at ordinal 0 (the ring wrapped, so its beginning is gone).
    pub fn new(trace: Trace<'a>) -> Result<Self, Error> {
        if trace.first_ordinal() != 0 {
            return Err(Error::PrefixLost { first_ordinal: trace.first_ordinal() });
        }
        Ok(Self { trace, index: 0 })
    }

    pub const fn position(&self) -> usize {
        self.index
    }

    pub const fn remaining(&self) -> usize {
        self.trace.len() - self.index
    }

    /// Consume the next record; it must have exactly `anchor`, `kind`, and
    /// `source`. Any difference is the first divergence and is returned.
    pub fn take(&mut self, anchor: u64, kind: Kind, source: u16) -> Result<Record, Error> {
        if self.index >= self.trace.len() {
            return Err(Error::Missing { index: self.index, anchor, kind });
        }
        let index = self.index;
        let record = self.trace.record(index)?;
        if record.anchor != anchor {
            return Err(Error::Anchor { index, recorded: record.anchor, requested: anchor });
        }
        if record.kind != kind {
            return Err(Error::KindMismatch { index, recorded: record.kind, requested: kind });
        }
        if record.source != source {
            return Err(Error::SourceMismatch { index, recorded: record.source, requested: source });
        }
        self.index += 1;
        Ok(record)
    }

    /// Consume the next record as a mark with id `id` and digest `digest`.
    /// A repeated mark with the same id but a different digest is the first
    /// visible state divergence.
    pub fn mark(&mut self, anchor: u64, source: u16, id: u64, digest: u64) -> Result<(), Error> {
        let index = self.index;
        let record = self.take(anchor, Kind::Mark, source)?;
        if record.a != id {
            return Err(Error::MarkIdentity { index, recorded: record.a, expected: id });
        }
        if record.b != digest {
            return Err(Error::MarkDigest { index, id, recorded: record.b, computed: digest });
        }
        Ok(())
    }

    /// The replay ends cleanly only when every record was consumed.
    pub fn finish(self) -> Result<(), Error> {
        if self.index != self.trace.len() {
            let record = self.trace.record(self.index)?;
            return Err(Error::Unconsumed {
                index: self.index,
                anchor: record.anchor,
                kind: record.kind,
            });
        }
        Ok(())
    }
}
