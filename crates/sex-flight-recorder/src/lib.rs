//! Deterministic ring-3 server crash record/replay flight recorder (`SXFR` v1).
//!
//! Records non-deterministic inputs (`IpcRequest`, `TimerTick`, `MmioRead`, `IrqSignal`)
//! and periodic `StateCheckpoint` hashes into a bounded 1,024-entry circular buffer per
//! x17 ring-3 server (`sexgpu-nv`, `sexnet`, `sexfiles`, `sexdisplay`, `sexbell`).
//!
//! On crash or panic, [`FlightRecorder::export_crash_bundle`] serializes the active ring
//! window in strict chronological order (oldest -> newest) into a compact `SXFR` v1 binary
//! bundle sealed with IEEE 802.3 CRC32. [`FlightReplayer::from_bundle`] verifies the bundle
//! fail-closed and deterministically steps a host-side [`ReplayTarget`] state machine while
//! verifying every [`FlightEvent::StateCheckpoint`].

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::vec::Vec;
use core::fmt;

/// Default bounded circular buffer capacity per ring-3 server.
pub const RING_CAPACITY: usize = 1024;

/// 4-byte wire magic identifying a SexOS Flight Recorder bundle.
pub const BUNDLE_MAGIC: [u8; 4] = *b"SXFR";

/// Current `SXFR` binary wire format version.
pub const BUNDLE_VERSION: u16 = 1;

/// Fixed `SXFR` v1 header size in bytes:
/// magic(4) + version(2) + server_kind(2) + panic_code(4) + event_count(4)
/// + total_recorded(8) + dropped_events(8) + final_state_hash(8) = 40 bytes.
pub const HEADER_SIZE: usize = 40;

/// Trailing IEEE 802.3 CRC32 checksum size in bytes.
pub const CRC32_TRAILER_SIZE: usize = 4;

const TAG_IPC_REQUEST: u8 = 1;
const TAG_TIMER_TICK: u8 = 2;
const TAG_MMIO_READ: u8 = 3;
const TAG_IRQ_SIGNAL: u8 = 4;
const TAG_STATE_CHECKPOINT: u8 = 5;

const SIZE_IPC_REQUEST: usize = 1 + 4 + 4 + (4 * 8);
const SIZE_TIMER_TICK: usize = 1 + 8;
const SIZE_MMIO_READ: usize = 1 + 1 + 4 + 8;
const SIZE_IRQ_SIGNAL: usize = 1 + 2;
const SIZE_STATE_CHECKPOINT: usize = 1 + 8;

/// Identifies which x17 ring-3 server produced a flight recording.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum ServerKind {
    Unknown = 0,
    SexGpuNv = 1,
    SexNet = 2,
    SexFiles = 3,
    SexDisplay = 4,
    SexBell = 5,
}

impl ServerKind {
    /// Convert a wire `u16` into a [`ServerKind`], failing closed on unknown values.
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            0 => Some(Self::Unknown),
            1 => Some(Self::SexGpuNv),
            2 => Some(Self::SexNet),
            3 => Some(Self::SexFiles),
            4 => Some(Self::SexDisplay),
            5 => Some(Self::SexBell),
            _ => None,
        }
    }

    /// Encode this [`ServerKind`] as its wire `u16` tag.
    pub const fn as_u16(self) -> u16 {
        self as u16
    }
}

/// Non-deterministic input or deterministic state checkpoint recorded by a ring-3 server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlightEvent {
    /// Incoming IPC request from a caller protection domain.
    IpcRequest {
        op: u32,
        caller_pd: u32,
        words: [u64; 4],
    },
    /// Monotonic timer tick observed by the server (microseconds).
    TimerTick { now_us: u64 },
    /// Hardware MMIO register read value observed from a PCI BAR.
    MmioRead { bar: u8, offset: u32, value: u64 },
    /// Interrupt vector delivery notification.
    IrqSignal { vector: u16 },
    /// Deterministic digest of the server's internal state for replay parity verification.
    StateCheckpoint { state_hash: u64 },
}

impl FlightEvent {
    const fn encoded_len(&self) -> usize {
        match self {
            Self::IpcRequest { .. } => SIZE_IPC_REQUEST,
            Self::TimerTick { .. } => SIZE_TIMER_TICK,
            Self::MmioRead { .. } => SIZE_MMIO_READ,
            Self::IrqSignal { .. } => SIZE_IRQ_SIGNAL,
            Self::StateCheckpoint { .. } => SIZE_STATE_CHECKPOINT,
        }
    }

    fn encode(&self, out: &mut Vec<u8>) {
        match *self {
            Self::IpcRequest {
                op,
                caller_pd,
                words,
            } => {
                out.push(TAG_IPC_REQUEST);
                out.extend_from_slice(&op.to_le_bytes());
                out.extend_from_slice(&caller_pd.to_le_bytes());
                for word in words {
                    out.extend_from_slice(&word.to_le_bytes());
                }
            }
            Self::TimerTick { now_us } => {
                out.push(TAG_TIMER_TICK);
                out.extend_from_slice(&now_us.to_le_bytes());
            }
            Self::MmioRead { bar, offset, value } => {
                out.push(TAG_MMIO_READ);
                out.push(bar);
                out.extend_from_slice(&offset.to_le_bytes());
                out.extend_from_slice(&value.to_le_bytes());
            }
            Self::IrqSignal { vector } => {
                out.push(TAG_IRQ_SIGNAL);
                out.extend_from_slice(&vector.to_le_bytes());
            }
            Self::StateCheckpoint { state_hash } => {
                out.push(TAG_STATE_CHECKPOINT);
                out.extend_from_slice(&state_hash.to_le_bytes());
            }
        }
    }

    fn decode(input: &[u8]) -> Result<(Self, usize), BundleError> {
        let tag = *input.first().ok_or(BundleError::Truncated)?;
        match tag {
            TAG_IPC_REQUEST => {
                if input.len() < SIZE_IPC_REQUEST {
                    return Err(BundleError::Truncated);
                }
                let op = read_u32_le(input, 1)?;
                let caller_pd = read_u32_le(input, 5)?;
                let words = [
                    read_u64_le(input, 9)?,
                    read_u64_le(input, 17)?,
                    read_u64_le(input, 25)?,
                    read_u64_le(input, 33)?,
                ];
                Ok((
                    Self::IpcRequest {
                        op,
                        caller_pd,
                        words,
                    },
                    SIZE_IPC_REQUEST,
                ))
            }
            TAG_TIMER_TICK => {
                if input.len() < SIZE_TIMER_TICK {
                    return Err(BundleError::Truncated);
                }
                let now_us = read_u64_le(input, 1)?;
                Ok((Self::TimerTick { now_us }, SIZE_TIMER_TICK))
            }
            TAG_MMIO_READ => {
                if input.len() < SIZE_MMIO_READ {
                    return Err(BundleError::Truncated);
                }
                let bar = input[1];
                let offset = read_u32_le(input, 2)?;
                let value = read_u64_le(input, 6)?;
                Ok((Self::MmioRead { bar, offset, value }, SIZE_MMIO_READ))
            }
            TAG_IRQ_SIGNAL => {
                if input.len() < SIZE_IRQ_SIGNAL {
                    return Err(BundleError::Truncated);
                }
                let vector = read_u16_le(input, 1)?;
                Ok((Self::IrqSignal { vector }, SIZE_IRQ_SIGNAL))
            }
            TAG_STATE_CHECKPOINT => {
                if input.len() < SIZE_STATE_CHECKPOINT {
                    return Err(BundleError::Truncated);
                }
                let state_hash = read_u64_le(input, 1)?;
                Ok((Self::StateCheckpoint { state_hash }, SIZE_STATE_CHECKPOINT))
            }
            unknown => Err(BundleError::UnknownEventTag(unknown)),
        }
    }
}

/// A recorded event paired with its monotonic 0-based global sequence number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordedEvent {
    /// Global 0-based sequence number assigned when the event was recorded.
    pub seq: u64,
    /// The recorded non-deterministic input or checkpoint.
    pub event: FlightEvent,
}

/// Bounded circular flight recorder maintained by each ring-3 server.
#[derive(Debug, Clone)]
pub struct FlightRecorder {
    server: ServerKind,
    capacity: usize,
    entries: Vec<RecordedEvent>,
    write_pos: usize,
    total_recorded: u64,
}

impl FlightRecorder {
    /// Create a new flight recorder with the standard [`RING_CAPACITY`] (1,024 entries).
    pub fn new(server: ServerKind) -> Self {
        Self::with_capacity(server, RING_CAPACITY)
    }

    /// Create a new flight recorder with an explicit ring capacity (clamped to `1..=RING_CAPACITY`).
    pub fn with_capacity(server: ServerKind, capacity: usize) -> Self {
        let clamped = if capacity == 0 {
            1
        } else if capacity > RING_CAPACITY {
            RING_CAPACITY
        } else {
            capacity
        };
        Self {
            server,
            capacity: clamped,
            entries: Vec::with_capacity(clamped),
            write_pos: 0,
            total_recorded: 0,
        }
    }

    /// Which ring-3 server this recorder belongs to.
    pub const fn server(&self) -> ServerKind {
        self.server
    }

    /// Maximum number of events retained in the circular buffer.
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of events currently retained in the circular buffer.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no events have been recorded yet.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total number of events ever passed to [`Self::record`] (including evicted events).
    pub const fn total_recorded(&self) -> u64 {
        self.total_recorded
    }

    /// Number of oldest events evicted due to ring wrap-around.
    pub fn dropped_events(&self) -> u64 {
        self.total_recorded.saturating_sub(self.entries.len() as u64)
    }

    /// Global sequence number of the oldest event currently retained (or `total_recorded` if empty).
    pub fn first_seq(&self) -> u64 {
        self.dropped_events()
    }

    /// Reset the circular buffer and sequence counters.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.write_pos = 0;
        self.total_recorded = 0;
    }

    /// Record a single event into the bounded circular buffer.
    ///
    /// When the buffer is full, the oldest entry is overwritten in O(1) with zero heap allocation.
    /// Returns the global 0-based sequence number assigned to this event.
    pub fn record(&mut self, event: FlightEvent) -> u64 {
        let seq = self.total_recorded;
        self.total_recorded = self.total_recorded.saturating_add(1);
        let entry = RecordedEvent { seq, event };

        if self.entries.len() < self.capacity {
            self.entries.push(entry);
            self.write_pos = if self.entries.len() == self.capacity {
                0
            } else {
                self.entries.len()
            };
        } else {
            self.entries[self.write_pos] = entry;
            self.write_pos += 1;
            if self.write_pos == self.capacity {
                self.write_pos = 0;
            }
        }
        seq
    }

    /// Iterate over retained events in strict chronological order (oldest -> newest).
    pub fn iter_chronological(&self) -> ChronologicalIter<'_> {
        let (first, second) = if self.entries.len() < self.capacity || self.write_pos == 0 {
            (self.entries.as_slice(), &[][..])
        } else {
            (
                &self.entries[self.write_pos..],
                &self.entries[..self.write_pos],
            )
        };
        ChronologicalIter {
            first: first.iter(),
            second: second.iter(),
        }
    }

    /// Export the active ring window (oldest -> newest) into a compact `SXFR` v1 binary bundle
    /// sealed with an IEEE 802.3 CRC32 trailer.
    pub fn export_crash_bundle(&self, panic_code: u32, final_state_hash: u64) -> Vec<u8> {
        let event_count = self.entries.len() as u32;
        let dropped = self.dropped_events();

        let mut payload_len: usize = 0;
        for entry in self.iter_chronological() {
            payload_len += entry.event.encoded_len();
        }

        let mut wire = Vec::with_capacity(HEADER_SIZE + payload_len + CRC32_TRAILER_SIZE);

        // Header (40 bytes, little-endian)
        wire.extend_from_slice(&BUNDLE_MAGIC);
        wire.extend_from_slice(&BUNDLE_VERSION.to_le_bytes());
        wire.extend_from_slice(&self.server.as_u16().to_le_bytes());
        wire.extend_from_slice(&panic_code.to_le_bytes());
        wire.extend_from_slice(&event_count.to_le_bytes());
        wire.extend_from_slice(&self.total_recorded.to_le_bytes());
        wire.extend_from_slice(&dropped.to_le_bytes());
        wire.extend_from_slice(&final_state_hash.to_le_bytes());

        // Body (oldest -> newest)
        for entry in self.iter_chronological() {
            entry.event.encode(&mut wire);
        }

        // Trailer: IEEE 802.3 CRC32 over header + body
        let crc = crc32_ieee(&wire);
        wire.extend_from_slice(&crc.to_le_bytes());
        wire
    }
}

/// Iterator yielding retained [`RecordedEvent`] items from oldest to newest across ring wrap-around.
pub struct ChronologicalIter<'a> {
    first: core::slice::Iter<'a, RecordedEvent>,
    second: core::slice::Iter<'a, RecordedEvent>,
}

impl<'a> Iterator for ChronologicalIter<'a> {
    type Item = &'a RecordedEvent;

    fn next(&mut self) -> Option<Self::Item> {
        self.first.next().or_else(|| self.second.next())
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.first.len() + self.second.len();
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for ChronologicalIter<'_> {}

/// Header metadata decoded from a verified `SXFR` v1 crash bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BundleMetadata {
    pub server: ServerKind,
    pub panic_code: u32,
    pub event_count: u32,
    pub total_recorded: u64,
    pub dropped_events: u64,
    pub final_state_hash: u64,
}

/// Fail-closed parsing and integrity errors returned by [`FlightReplayer::from_bundle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BundleError {
    /// Wire buffer ended before header, trailer, or an event payload completed.
    Truncated,
    /// Leading 4 bytes did not match `b"SXFR"`.
    InvalidMagic,
    /// Unsupported wire format version (only v1 is accepted).
    UnsupportedVersion(u16),
    /// Header contained an unrecognized [`ServerKind`] identifier.
    UnknownServerKind(u16),
    /// IEEE 802.3 CRC32 verification failed (bit-flip, tamper, or truncation).
    CrcMismatch { expected: u32, actual: u32 },
    /// Header counters violated invariants (`dropped + event_count != total_recorded` or `event_count > RING_CAPACITY`).
    CorruptHeader,
    /// Encountered an unrecognized event tag byte in the payload.
    UnknownEventTag(u8),
    /// Payload contained unexpected trailing bytes after `event_count` events.
    TrailingBytes(usize),
}

impl fmt::Display for BundleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Truncated => write!(f, "SXFR bundle truncated"),
            Self::InvalidMagic => write!(f, "invalid SXFR magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported SXFR version {v}"),
            Self::UnknownServerKind(k) => write!(f, "unknown server kind {k}"),
            Self::CrcMismatch { expected, actual } => {
                write!(
                    f,
                    "SXFR CRC32 mismatch: expected 0x{expected:08x}, actual 0x{actual:08x}"
                )
            }
            Self::CorruptHeader => write!(f, "corrupt SXFR header invariants"),
            Self::UnknownEventTag(tag) => write!(f, "unknown SXFR event tag {tag}"),
            Self::TrailingBytes(n) => write!(f, "unexpected {n} trailing bytes in SXFR payload"),
        }
    }
}

/// Deterministic state machine interface implemented by ring-3 servers (or host harnesses)
/// to replay recorded flight events.
pub trait ReplayTarget {
    /// Apply a recorded non-deterministic input event (`IpcRequest`, `TimerTick`, `MmioRead`, `IrqSignal`).
    fn apply_event(&mut self, event: &FlightEvent);

    /// Compute the deterministic 64-bit hash of the server's current state.
    fn state_hash(&self) -> u64;
}

/// Exact mismatch diagnostics reported when replay state diverges from a recorded checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DivergenceError {
    /// 0-based index within the replayed bundle window (`0..event_count`, or `event_count` for final hash).
    pub event_index: usize,
    /// Global sequence number of the checkpoint (`dropped_events + event_index`).
    pub seq: u64,
    /// State hash recorded during the original run.
    pub expected_hash: u64,
    /// State hash computed by the replayed state machine.
    pub actual_hash: u64,
}

impl fmt::Display for DivergenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "replay divergence at event_index={} (seq={}): expected 0x{:016x}, actual 0x{:016x}",
            self.event_index, self.seq, self.expected_hash, self.actual_hash
        )
    }
}

/// Outcome of advancing [`FlightReplayer::step`] by one event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome {
    /// Applied a non-checkpoint input event to the target state machine.
    Applied { event_index: usize, seq: u64 },
    /// Verified a `StateCheckpoint` and confirmed exact hash parity.
    CheckpointMatched {
        event_index: usize,
        seq: u64,
        state_hash: u64,
    },
    /// All events in the bundle have been replayed.
    Finished,
}

/// Summary returned after [`FlightReplayer::replay_all`] completes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplayReport {
    pub events_replayed: usize,
    pub checkpoints_verified: usize,
    pub final_state_hash: u64,
    pub final_hash_matched: bool,
    pub panic_code: u32,
    pub dropped_events: u64,
}

/// Verified `SXFR` v1 crash bundle replayer.
#[derive(Debug, Clone)]
pub struct FlightReplayer {
    metadata: BundleMetadata,
    events: Vec<RecordedEvent>,
    cursor: usize,
    checkpoints_verified: usize,
}

impl FlightReplayer {
    /// Parse and verify an `SXFR` v1 binary crash bundle fail-closed.
    ///
    /// Rejects invalid magic, unsupported versions, CRC32 mismatches, truncation,
    /// inconsistent header counters, unknown event tags, and trailing garbage bytes.
    pub fn from_bundle(wire: &[u8]) -> Result<Self, BundleError> {
        if wire.len() < HEADER_SIZE + CRC32_TRAILER_SIZE {
            return Err(BundleError::Truncated);
        }

        if wire[0..4] != BUNDLE_MAGIC {
            return Err(BundleError::InvalidMagic);
        }

        let version = read_u16_le(wire, 4)?;
        if version != BUNDLE_VERSION {
            return Err(BundleError::UnsupportedVersion(version));
        }

        let signed_len = wire.len() - CRC32_TRAILER_SIZE;
        let (signed_bytes, crc_bytes) = wire.split_at(signed_len);
        let expected_crc = read_u32_le(crc_bytes, 0)?;
        let actual_crc = crc32_ieee(signed_bytes);
        if actual_crc != expected_crc {
            return Err(BundleError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let server_raw = read_u16_le(signed_bytes, 6)?;
        let server =
            ServerKind::from_u16(server_raw).ok_or(BundleError::UnknownServerKind(server_raw))?;
        let panic_code = read_u32_le(signed_bytes, 8)?;
        let event_count = read_u32_le(signed_bytes, 12)?;
        let total_recorded = read_u64_le(signed_bytes, 16)?;
        let dropped_events = read_u64_le(signed_bytes, 24)?;
        let final_state_hash = read_u64_le(signed_bytes, 32)?;

        let count_usize = event_count as usize;
        if count_usize > RING_CAPACITY {
            return Err(BundleError::CorruptHeader);
        }
        if dropped_events.checked_add(u64::from(event_count)) != Some(total_recorded) {
            return Err(BundleError::CorruptHeader);
        }

        let payload = &signed_bytes[HEADER_SIZE..];
        let mut events = Vec::with_capacity(count_usize);
        let mut offset = 0usize;

        for idx in 0..count_usize {
            let (event, consumed) = FlightEvent::decode(&payload[offset..])?;
            offset += consumed;
            let seq = dropped_events
                .checked_add(idx as u64)
                .ok_or(BundleError::CorruptHeader)?;
            events.push(RecordedEvent { seq, event });
        }

        if offset != payload.len() {
            return Err(BundleError::TrailingBytes(payload.len() - offset));
        }

        Ok(Self {
            metadata: BundleMetadata {
                server,
                panic_code,
                event_count,
                total_recorded,
                dropped_events,
                final_state_hash,
            },
            events,
            cursor: 0,
            checkpoints_verified: 0,
        })
    }

    /// Decoded header metadata for this crash bundle.
    pub const fn metadata(&self) -> BundleMetadata {
        self.metadata
    }

    /// Chronological slice (oldest -> newest) of recorded events in this bundle.
    pub fn events(&self) -> &[RecordedEvent] {
        &self.events
    }

    /// Index of the next event to replay (`0..=events().len()`).
    pub const fn cursor(&self) -> usize {
        self.cursor
    }

    /// Number of events remaining to be replayed.
    pub fn remaining(&self) -> usize {
        self.events.len().saturating_sub(self.cursor)
    }

    /// Returns `true` when all events have been replayed.
    pub fn is_finished(&self) -> bool {
        self.cursor >= self.events.len()
    }

    /// Reset replay cursor to the start of the bundle so it can be replayed again.
    pub fn reset(&mut self) {
        self.cursor = 0;
        self.checkpoints_verified = 0;
    }

    /// Advance replay by a single event.
    ///
    /// For input events, feeds the exact recorded input to `target.apply_event(...)`.
    /// For [`FlightEvent::StateCheckpoint`], computes `target.state_hash()` and fails closed
    /// with [`DivergenceError`] (pinpointing the exact `event_index` and `seq`) on mismatch.
    pub fn step<T: ReplayTarget>(&mut self, target: &mut T) -> Result<StepOutcome, DivergenceError> {
        if self.cursor >= self.events.len() {
            return Ok(StepOutcome::Finished);
        }

        let event_index = self.cursor;
        let entry = self.events[event_index];

        match entry.event {
            FlightEvent::StateCheckpoint { state_hash } => {
                let actual_hash = target.state_hash();
                if actual_hash != state_hash {
                    return Err(DivergenceError {
                        event_index,
                        seq: entry.seq,
                        expected_hash: state_hash,
                        actual_hash,
                    });
                }
                self.cursor += 1;
                self.checkpoints_verified += 1;
                Ok(StepOutcome::CheckpointMatched {
                    event_index,
                    seq: entry.seq,
                    state_hash,
                })
            }
            _ => {
                target.apply_event(&entry.event);
                self.cursor += 1;
                Ok(StepOutcome::Applied {
                    event_index,
                    seq: entry.seq,
                })
            }
        }
    }

    /// Replay all remaining events in chronological order, halting immediately on any
    /// checkpoint divergence.
    pub fn replay_all<T: ReplayTarget>(
        &mut self,
        target: &mut T,
    ) -> Result<ReplayReport, DivergenceError> {
        loop {
            match self.step(target)? {
                StepOutcome::Finished => break,
                StepOutcome::Applied { .. } | StepOutcome::CheckpointMatched { .. } => {}
            }
        }

        let actual_final = target.state_hash();
        Ok(ReplayReport {
            events_replayed: self.events.len(),
            checkpoints_verified: self.checkpoints_verified,
            final_state_hash: actual_final,
            final_hash_matched: actual_final == self.metadata.final_state_hash,
            panic_code: self.metadata.panic_code,
            dropped_events: self.metadata.dropped_events,
        })
    }

    /// Replay all remaining events and also enforce exact parity with `metadata().final_state_hash`.
    pub fn replay_all_strict<T: ReplayTarget>(
        &mut self,
        target: &mut T,
    ) -> Result<ReplayReport, DivergenceError> {
        let report = self.replay_all(target)?;
        if !report.final_hash_matched {
            return Err(DivergenceError {
                event_index: self.events.len(),
                seq: self.metadata.total_recorded,
                expected_hash: self.metadata.final_state_hash,
                actual_hash: report.final_state_hash,
            });
        }
        Ok(report)
    }
}

/// Pure-integer FNV-1a 64-bit state hasher for deterministic [`ReplayTarget::state_hash`] digests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateHasher {
    state: u64,
}

impl StateHasher {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    /// Start a new FNV-1a 64-bit state hash.
    pub const fn new() -> Self {
        Self {
            state: Self::FNV_OFFSET_BASIS,
        }
    }

    /// Mix a byte slice into the hash.
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state ^= u64::from(b);
            self.state = self.state.wrapping_mul(Self::FNV_PRIME);
        }
    }

    /// Mix a `u32` (little-endian) into the hash.
    pub fn write_u32(&mut self, value: u32) {
        self.write_bytes(&value.to_le_bytes());
    }

    /// Mix a `u64` (little-endian) into the hash.
    pub fn write_u64(&mut self, value: u64) {
        self.write_bytes(&value.to_le_bytes());
    }

    /// Finalize and return the 64-bit state hash.
    pub const fn finish(self) -> u64 {
        self.state
    }
}

impl Default for StateHasher {
    fn default() -> Self {
        Self::new()
    }
}

/// Compile-time IEEE 802.3 CRC32 lookup table (reversed polynomial `0xEDB8_8320`).
const CRC32_TABLE: [u32; 256] = make_crc32_table();

const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

/// Compute the IEEE 802.3 CRC32 checksum of `data`.
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        let idx = ((crc ^ u32::from(byte)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    !crc
}

fn read_u16_le(buf: &[u8], offset: usize) -> Result<u16, BundleError> {
    let end = offset.checked_add(2).ok_or(BundleError::Truncated)?;
    let slice = buf.get(offset..end).ok_or(BundleError::Truncated)?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(buf: &[u8], offset: usize) -> Result<u32, BundleError> {
    let end = offset.checked_add(4).ok_or(BundleError::Truncated)?;
    let slice = buf.get(offset..end).ok_or(BundleError::Truncated)?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(buf: &[u8], offset: usize) -> Result<u64, BundleError> {
    let end = offset.checked_add(8).ok_or(BundleError::Truncated)?;
    let slice = buf.get(offset..end).ok_or(BundleError::Truncated)?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    /// Deterministic mock ring-3 server (`sexgpu-nv`) used to validate record/replay parity
    /// and divergence detection.
    #[derive(Debug, Clone)]
    struct MockGpuServer {
        last_tick_us: u64,
        command_count: u64,
        reg_accum: u64,
        irq_count: u64,
        last_caller_pd: u32,
        inject_bug_on_mmio_offset: Option<u32>,
    }

    impl MockGpuServer {
        fn new() -> Self {
            Self {
                last_tick_us: 0,
                command_count: 0,
                reg_accum: 0,
                irq_count: 0,
                last_caller_pd: 0,
                inject_bug_on_mmio_offset: None,
            }
        }

        fn with_bug_on_mmio(offset: u32) -> Self {
            let mut s = Self::new();
            s.inject_bug_on_mmio_offset = Some(offset);
            s
        }
    }

    impl ReplayTarget for MockGpuServer {
        fn apply_event(&mut self, event: &FlightEvent) {
            match *event {
                FlightEvent::IpcRequest {
                    op,
                    caller_pd,
                    words,
                } => {
                    self.command_count = self.command_count.wrapping_add(1);
                    self.last_caller_pd = caller_pd;
                    let mix = u64::from(op)
                        .wrapping_mul(31)
                        .wrapping_add(words[0])
                        .wrapping_add(words[1].rotate_left(7))
                        .wrapping_add(words[2].rotate_left(13))
                        .wrapping_add(words[3].rotate_left(29));
                    self.reg_accum = self.reg_accum.wrapping_add(mix);
                }
                FlightEvent::TimerTick { now_us } => {
                    self.last_tick_us = now_us;
                }
                FlightEvent::MmioRead { bar, offset, value } => {
                    let effective_value = if self.inject_bug_on_mmio_offset == Some(offset) {
                        value ^ 0xDEAD_BEEF
                    } else {
                        value
                    };
                    let tag = (u64::from(bar) << 32) | u64::from(offset);
                    self.reg_accum = self.reg_accum.wrapping_add(tag ^ effective_value);
                }
                FlightEvent::IrqSignal { vector } => {
                    self.irq_count = self.irq_count.wrapping_add(1);
                    self.reg_accum = self
                        .reg_accum
                        .wrapping_add(u64::from(vector).wrapping_mul(17));
                }
                FlightEvent::StateCheckpoint { .. } => {}
            }
        }

        fn state_hash(&self) -> u64 {
            let mut h = StateHasher::new();
            h.write_u64(self.last_tick_us);
            h.write_u64(self.command_count);
            h.write_u64(self.reg_accum);
            h.write_u64(self.irq_count);
            h.write_u32(self.last_caller_pd);
            h.finish()
        }
    }

    fn reseal_crc(wire: &mut [u8]) {
        let len = wire.len();
        let crc = crc32_ieee(&wire[..len - CRC32_TRAILER_SIZE]);
        wire[len - CRC32_TRAILER_SIZE..].copy_from_slice(&crc.to_le_bytes());
    }

    #[test]
    fn crc32_ieee_matches_standard_vector() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_ieee(b""), 0x0000_0000);
    }

    #[test]
    fn empty_recorder_exports_and_replays_cleanly() {
        let rec = FlightRecorder::new(ServerKind::SexBell);
        assert!(rec.is_empty());
        assert_eq!(rec.len(), 0);
        assert_eq!(rec.dropped_events(), 0);
        assert_eq!(rec.first_seq(), 0);

        let bundle = rec.export_crash_bundle(0xE001, 0x1234_5678_9ABC_DEF0);
        assert_eq!(bundle.len(), HEADER_SIZE + CRC32_TRAILER_SIZE);

        let mut replayer = FlightReplayer::from_bundle(&bundle).expect("valid empty bundle");
        let meta = replayer.metadata();
        assert_eq!(meta.server, ServerKind::SexBell);
        assert_eq!(meta.panic_code, 0xE001);
        assert_eq!(meta.event_count, 0);
        assert_eq!(meta.total_recorded, 0);
        assert_eq!(meta.dropped_events, 0);
        assert_eq!(meta.final_state_hash, 0x1234_5678_9ABC_DEF0);
        assert!(replayer.is_finished());

        let mut srv = MockGpuServer::new();
        assert_eq!(replayer.step(&mut srv), Ok(StepOutcome::Finished));
    }

    #[test]
    fn ring_below_capacity_preserves_insertion_order() {
        let mut rec = FlightRecorder::new(ServerKind::SexNet);
        for i in 0u64..10 {
            let seq = rec.record(FlightEvent::TimerTick { now_us: i * 100 });
            assert_eq!(seq, i);
        }

        assert_eq!(rec.len(), 10);
        assert_eq!(rec.total_recorded(), 10);
        assert_eq!(rec.dropped_events(), 0);
        assert_eq!(rec.first_seq(), 0);

        let collected: Vec<RecordedEvent> = rec.iter_chronological().copied().collect();
        assert_eq!(collected.len(), 10);
        for (idx, item) in collected.iter().enumerate() {
            assert_eq!(item.seq, idx as u64);
            assert_eq!(
                item.event,
                FlightEvent::TimerTick {
                    now_us: (idx as u64) * 100
                }
            );
        }
    }

    #[test]
    fn ring_exact_capacity_no_drops() {
        let mut rec = FlightRecorder::new(ServerKind::SexFiles);
        for i in 0..(RING_CAPACITY as u64) {
            let seq = rec.record(FlightEvent::TimerTick { now_us: i });
            assert_eq!(seq, i);
        }

        assert_eq!(rec.len(), RING_CAPACITY);
        assert_eq!(rec.total_recorded(), RING_CAPACITY as u64);
        assert_eq!(rec.dropped_events(), 0);
        assert_eq!(rec.first_seq(), 0);

        let items: Vec<RecordedEvent> = rec.iter_chronological().copied().collect();
        assert_eq!(items.first().unwrap().seq, 0);
        assert_eq!(items.last().unwrap().seq, (RING_CAPACITY - 1) as u64);
    }

    #[test]
    fn ring_wrap_around_single_overflow_chronological_order() {
        let mut rec = FlightRecorder::new(ServerKind::SexDisplay);
        let total = (RING_CAPACITY as u64) + 1;
        for i in 0..total {
            rec.record(FlightEvent::TimerTick { now_us: i * 10 });
        }

        assert_eq!(rec.len(), RING_CAPACITY);
        assert_eq!(rec.total_recorded(), total);
        assert_eq!(rec.dropped_events(), 1);
        assert_eq!(rec.first_seq(), 1);

        let items: Vec<RecordedEvent> = rec.iter_chronological().copied().collect();
        assert_eq!(items.len(), RING_CAPACITY);
        for (idx, item) in items.iter().enumerate() {
            let expected_seq = 1 + idx as u64;
            assert_eq!(item.seq, expected_seq);
            assert_eq!(
                item.event,
                FlightEvent::TimerTick {
                    now_us: expected_seq * 10
                }
            );
        }
    }

    #[test]
    fn ring_wrap_around_multiple_rotations_chronological_order() {
        let mut rec = FlightRecorder::new(ServerKind::SexGpuNv);
        let total = 3_500u64;
        for i in 0..total {
            rec.record(FlightEvent::MmioRead {
                bar: (i & 3) as u8,
                offset: (i * 4) as u32,
                value: i.wrapping_mul(0x1_0001),
            });
        }

        let expected_dropped = total - RING_CAPACITY as u64;
        assert_eq!(rec.len(), RING_CAPACITY);
        assert_eq!(rec.total_recorded(), total);
        assert_eq!(rec.dropped_events(), expected_dropped);
        assert_eq!(rec.first_seq(), expected_dropped);

        let bundle = rec.export_crash_bundle(42, 0xCAFE_BABE);
        let replayer = FlightReplayer::from_bundle(&bundle).expect("wrapped bundle decodes");
        assert_eq!(replayer.metadata().total_recorded, total);
        assert_eq!(replayer.metadata().dropped_events, expected_dropped);
        assert_eq!(replayer.events().len(), RING_CAPACITY);

        for (idx, item) in replayer.events().iter().enumerate() {
            let expected_seq = expected_dropped + idx as u64;
            assert_eq!(item.seq, expected_seq);
            assert_eq!(
                item.event,
                FlightEvent::MmioRead {
                    bar: (expected_seq & 3) as u8,
                    offset: (expected_seq * 4) as u32,
                    value: expected_seq.wrapping_mul(0x1_0001),
                }
            );
        }
    }

    #[test]
    fn binary_round_trip_all_event_kinds() {
        let mut rec = FlightRecorder::new(ServerKind::SexGpuNv);
        let sample_events = [
            FlightEvent::IpcRequest {
                op: 0,
                caller_pd: 0,
                words: [0, 1, u64::MAX, 0x0123_4567_89AB_CDEF],
            },
            FlightEvent::IpcRequest {
                op: u32::MAX,
                caller_pd: 0x1337,
                words: [10, 20, 30, 40],
            },
            FlightEvent::TimerTick { now_us: 0 },
            FlightEvent::TimerTick { now_us: u64::MAX },
            FlightEvent::MmioRead {
                bar: 0,
                offset: 0,
                value: 0,
            },
            FlightEvent::MmioRead {
                bar: u8::MAX,
                offset: u32::MAX,
                value: u64::MAX,
            },
            FlightEvent::IrqSignal { vector: 0 },
            FlightEvent::IrqSignal { vector: u16::MAX },
            FlightEvent::StateCheckpoint { state_hash: 0 },
            FlightEvent::StateCheckpoint {
                state_hash: 0xFEDC_BA98_7654_3210,
            },
        ];

        for &ev in &sample_events {
            rec.record(ev);
        }

        let bundle = rec.export_crash_bundle(0xBAD0_C0DE, 0xAAAA_BBBB_CCCC_DDDD);
        let replayer = FlightReplayer::from_bundle(&bundle).expect("round-trip decode");
        assert_eq!(replayer.metadata().server, ServerKind::SexGpuNv);
        assert_eq!(replayer.metadata().panic_code, 0xBAD0_C0DE);
        assert_eq!(replayer.metadata().event_count, sample_events.len() as u32);
        assert_eq!(
            replayer.metadata().final_state_hash,
            0xAAAA_BBBB_CCCC_DDDD
        );

        let decoded: Vec<FlightEvent> = replayer.events().iter().map(|e| e.event).collect();
        assert_eq!(decoded.as_slice(), &sample_events);
    }

    #[test]
    fn bundle_rejects_invalid_magic() {
        let rec = FlightRecorder::new(ServerKind::SexNet);
        let mut bundle = rec.export_crash_bundle(1, 2);
        bundle[0] = b'X';
        assert_eq!(
            FlightReplayer::from_bundle(&bundle).unwrap_err(),
            BundleError::InvalidMagic
        );
    }

    #[test]
    fn bundle_rejects_unsupported_version() {
        let rec = FlightRecorder::new(ServerKind::SexNet);
        let mut bundle = rec.export_crash_bundle(1, 2);
        bundle[4..6].copy_from_slice(&2u16.to_le_bytes());
        reseal_crc(&mut bundle);
        assert_eq!(
            FlightReplayer::from_bundle(&bundle).unwrap_err(),
            BundleError::UnsupportedVersion(2)
        );
    }

    #[test]
    fn bundle_rejects_single_bit_tamper_in_header() {
        let mut rec = FlightRecorder::new(ServerKind::SexFiles);
        rec.record(FlightEvent::IrqSignal { vector: 48 });
        let mut bundle = rec.export_crash_bundle(7, 99);
        // Flip 1 bit in panic_code field
        bundle[8] ^= 0x01;
        assert!(matches!(
            FlightReplayer::from_bundle(&bundle),
            Err(BundleError::CrcMismatch { .. })
        ));
    }

    #[test]
    fn bundle_rejects_single_bit_tamper_in_payload() {
        let mut rec = FlightRecorder::new(ServerKind::SexDisplay);
        rec.record(FlightEvent::IpcRequest {
            op: 9,
            caller_pd: 3,
            words: [1, 2, 3, 4],
        });
        let mut bundle = rec.export_crash_bundle(5, 55);
        // Flip 1 bit inside the encoded IpcRequest payload
        bundle[HEADER_SIZE + 5] ^= 0x80;
        assert!(matches!(
            FlightReplayer::from_bundle(&bundle),
            Err(BundleError::CrcMismatch { .. })
        ));
    }

    #[test]
    fn bundle_rejects_tamper_in_crc_trailer() {
        let mut rec = FlightRecorder::new(ServerKind::SexBell);
        rec.record(FlightEvent::TimerTick { now_us: 1234 });
        let mut bundle = rec.export_crash_bundle(0, 0);
        let last = bundle.len() - 1;
        bundle[last] ^= 0x04;
        assert!(matches!(
            FlightReplayer::from_bundle(&bundle),
            Err(BundleError::CrcMismatch { .. })
        ));
    }

    #[test]
    fn bundle_rejects_truncation_every_prefix_length() {
        let mut rec = FlightRecorder::new(ServerKind::SexGpuNv);
        rec.record(FlightEvent::IpcRequest {
            op: 1,
            caller_pd: 2,
            words: [11, 22, 33, 44],
        });
        rec.record(FlightEvent::MmioRead {
            bar: 1,
            offset: 0x100,
            value: 0xABCD,
        });
        rec.record(FlightEvent::IrqSignal { vector: 64 });
        let bundle = rec.export_crash_bundle(99, 12345);

        for cut in 0..bundle.len() {
            let res = FlightReplayer::from_bundle(&bundle[..cut]);
            assert!(
                matches!(
                    res,
                    Err(BundleError::Truncated) | Err(BundleError::CrcMismatch { .. })
                ),
                "cut={cut} unexpectedly produced {res:?}"
            );
        }
    }

    #[test]
    fn bundle_rejects_recomputed_crc_with_truncated_body_and_trailing_bytes() {
        let mut rec = FlightRecorder::new(ServerKind::SexNet);
        rec.record(FlightEvent::TimerTick { now_us: 500 });
        let valid = rec.export_crash_bundle(0, 0);

        // 1. Truncate 2 bytes of payload and recompute CRC32 -> must still fail with Truncated
        let mut truncated = valid[..valid.len() - CRC32_TRAILER_SIZE - 2].to_vec();
        let crc = crc32_ieee(&truncated);
        truncated.extend_from_slice(&crc.to_le_bytes());
        assert_eq!(
            FlightReplayer::from_bundle(&truncated).unwrap_err(),
            BundleError::Truncated
        );

        // 2. Append 3 trailing garbage bytes and recompute CRC32 -> must fail with TrailingBytes(3)
        let mut extended = valid[..valid.len() - CRC32_TRAILER_SIZE].to_vec();
        extended.extend_from_slice(&[0xAA, 0xBB, 0xCC]);
        let crc = crc32_ieee(&extended);
        extended.extend_from_slice(&crc.to_le_bytes());
        assert_eq!(
            FlightReplayer::from_bundle(&extended).unwrap_err(),
            BundleError::TrailingBytes(3)
        );
    }

    #[test]
    fn bundle_rejects_corrupt_header_invariants_and_unknown_tag() {
        let mut rec = FlightRecorder::new(ServerKind::SexGpuNv);
        rec.record(FlightEvent::IrqSignal { vector: 12 });
        let base = rec.export_crash_bundle(1, 2);

        // Unknown server kind (99)
        let mut bad_server = base.clone();
        bad_server[6..8].copy_from_slice(&99u16.to_le_bytes());
        reseal_crc(&mut bad_server);
        assert_eq!(
            FlightReplayer::from_bundle(&bad_server).unwrap_err(),
            BundleError::UnknownServerKind(99)
        );

        // Corrupt header: dropped_events + event_count != total_recorded
        let mut bad_counts = base.clone();
        bad_counts[24..32].copy_from_slice(&5u64.to_le_bytes());
        reseal_crc(&mut bad_counts);
        assert_eq!(
            FlightReplayer::from_bundle(&bad_counts).unwrap_err(),
            BundleError::CorruptHeader
        );

        // Corrupt header: event_count > RING_CAPACITY
        let mut too_many = base.clone();
        let over = (RING_CAPACITY as u32) + 1;
        too_many[12..16].copy_from_slice(&over.to_le_bytes());
        too_many[16..24].copy_from_slice(&u64::from(over).to_le_bytes());
        reseal_crc(&mut too_many);
        assert_eq!(
            FlightReplayer::from_bundle(&too_many).unwrap_err(),
            BundleError::CorruptHeader
        );

        // Unknown event tag byte
        let mut bad_tag = base;
        bad_tag[HEADER_SIZE] = 0x7F;
        reseal_crc(&mut bad_tag);
        assert_eq!(
            FlightReplayer::from_bundle(&bad_tag).unwrap_err(),
            BundleError::UnknownEventTag(0x7F)
        );
    }

    #[test]
    fn deterministic_replay_matches_all_checkpoints_and_final_hash() {
        let mut live_server = MockGpuServer::new();
        let mut recorder = FlightRecorder::new(ServerKind::SexGpuNv);

        let inputs = vec![
            FlightEvent::TimerTick { now_us: 1_000 },
            FlightEvent::IpcRequest {
                op: 10,
                caller_pd: 4,
                words: [0x1000, 0x2000, 3, 4],
            },
            FlightEvent::MmioRead {
                bar: 0,
                offset: 0x0400,
                value: 0x0001_0002,
            },
            FlightEvent::IrqSignal { vector: 51 },
            FlightEvent::TimerTick { now_us: 2_500 },
            FlightEvent::MmioRead {
                bar: 2,
                offset: 0x0800,
                value: 0x8000_0001,
            },
            FlightEvent::IpcRequest {
                op: 11,
                caller_pd: 7,
                words: [9, 8, 7, 6],
            },
        ];

        for (i, ev) in inputs.into_iter().enumerate() {
            live_server.apply_event(&ev);
            recorder.record(ev);
            if i % 2 == 1 {
                recorder.record(FlightEvent::StateCheckpoint {
                    state_hash: live_server.state_hash(),
                });
            }
        }

        let final_hash = live_server.state_hash();
        let bundle = recorder.export_crash_bundle(0xDEAD, final_hash);

        let mut replayer = FlightReplayer::from_bundle(&bundle).expect("bundle verified");
        let mut host_repro = MockGpuServer::new();
        let report = replayer
            .replay_all_strict(&mut host_repro)
            .expect("deterministic replay must match all checkpoints and final hash");

        assert_eq!(report.events_replayed, 10);
        assert_eq!(report.checkpoints_verified, 3);
        assert_eq!(report.final_state_hash, final_hash);
        assert!(report.final_hash_matched);
        assert_eq!(report.panic_code, 0xDEAD);
        assert_eq!(report.dropped_events, 0);
    }

    #[test]
    fn replay_detects_divergence_at_exact_event_index() {
        let mut live_server = MockGpuServer::new();
        let mut recorder = FlightRecorder::new(ServerKind::SexGpuNv);

        let e0 = FlightEvent::TimerTick { now_us: 100 };
        live_server.apply_event(&e0);
        recorder.record(e0); // index 0

        let cp1 = live_server.state_hash();
        recorder.record(FlightEvent::StateCheckpoint { state_hash: cp1 }); // index 1 (matches)

        let e2 = FlightEvent::MmioRead {
            bar: 0,
            offset: 0x0800,
            value: 0x1234,
        };
        live_server.apply_event(&e2);
        recorder.record(e2); // index 2 (regressed server diverges here)

        let e3 = FlightEvent::IrqSignal { vector: 33 };
        live_server.apply_event(&e3);
        recorder.record(e3); // index 3

        let cp4 = live_server.state_hash();
        recorder.record(FlightEvent::StateCheckpoint { state_hash: cp4 }); // index 4 (diverges!)

        let bundle = recorder.export_crash_bundle(77, live_server.state_hash());
        let mut replayer = FlightReplayer::from_bundle(&bundle).expect("valid bundle");

        let mut buggy_server = MockGpuServer::with_bug_on_mmio(0x0800);
        let err = replayer
            .replay_all(&mut buggy_server)
            .expect_err("must detect checkpoint divergence");

        assert_eq!(err.event_index, 4);
        assert_eq!(err.seq, 4);
        assert_eq!(err.expected_hash, cp4);
        assert_eq!(err.actual_hash, buggy_server.state_hash());
        assert_ne!(err.expected_hash, err.actual_hash);
        // Cursor stays positioned at the failing checkpoint for inspection.
        assert_eq!(replayer.cursor(), 4);
    }

    #[test]
    fn replay_step_by_step_and_reset_with_dropped_event_seq_accounting() {
        let mut recorder = FlightRecorder::with_capacity(ServerKind::SexFiles, 8);
        let mut live = MockGpuServer::new();

        // Record 12 events into an 8-entry ring so 4 oldest events are dropped (seq 0..4).
        for i in 0u64..12 {
            let ev = FlightEvent::TimerTick {
                now_us: (i + 1) * 1000,
            };
            live.apply_event(&ev);
            recorder.record(ev);
        }
        assert_eq!(recorder.dropped_events(), 4);
        assert_eq!(recorder.total_recorded(), 12);

        // Overwrite one more slot with a checkpoint (now 5 dropped: seq 0..5, retained: seq 5..13).
        let expected_cp = live.state_hash();
        recorder.record(FlightEvent::StateCheckpoint {
            state_hash: expected_cp,
        });
        assert_eq!(recorder.dropped_events(), 5);
        assert_eq!(recorder.total_recorded(), 13);

        let bundle = recorder.export_crash_bundle(13, expected_cp);
        let mut replayer = FlightReplayer::from_bundle(&bundle).expect("valid wrapped bundle");
        assert_eq!(replayer.metadata().dropped_events, 5);
        assert_eq!(replayer.metadata().total_recorded, 13);
        assert_eq!(replayer.remaining(), 8);

        // Step through all 8 retained events and verify global seq accounting (5..13).
        let mut host = MockGpuServer::new();
        for idx in 0..7usize {
            assert_eq!(
                replayer.step(&mut host),
                Ok(StepOutcome::Applied {
                    event_index: idx,
                    seq: 5 + idx as u64,
                })
            );
        }
        assert_eq!(
            replayer.step(&mut host),
            Ok(StepOutcome::CheckpointMatched {
                event_index: 7,
                seq: 12,
                state_hash: expected_cp,
            })
        );
        assert_eq!(replayer.step(&mut host), Ok(StepOutcome::Finished));
        assert!(replayer.is_finished());

        // Reset and replay against a diverged target -> reports exact event_index=7 and global seq=12.
        replayer.reset();
        assert_eq!(replayer.cursor(), 0);
        assert_eq!(replayer.remaining(), 8);

        let mut diverged = MockGpuServer::new();
        diverged.command_count = 999; // non-matching initial state
        let err = replayer
            .replay_all(&mut diverged)
            .expect_err("diverged initial state must fail checkpoint");
        assert_eq!(err.event_index, 7);
        assert_eq!(err.seq, 12);
        assert_eq!(err.expected_hash, expected_cp);
        assert_ne!(err.actual_hash, expected_cp);
    }
}
