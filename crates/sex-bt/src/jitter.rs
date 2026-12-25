// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Deterministic, zero-allocation `#![no_std]` A2DP/AVDTP RTP media packet jitter buffer
//! and sequence-number reorderer (RFC 3550).
//!
//! Designed for fixed-memory real-time audio pipelines (`RtpJitterBuffer<N, MAX_FRAME>`):
//! - Wraparound-safe 16-bit sequence comparison via [`seq_delta`].
//! - Bounds-checked RTP v2 header parsing (`RtpHeader`) with CSRC, header extension, and
//!   padding validation, zero panics, and `#![forbid(unsafe_code)]`.
//! - Fixed power-of-2 ring storage (`N >= 2`) with prebuffer playout delay, out-of-order
//!   reordering, duplicate and late-packet rejection, PLC gap concealment, and window
//!   jump resynchronization.

#![forbid(unsafe_code)]

use core::fmt;

/// RTP protocol version supported by [`RtpHeader`].
pub const RTP_VERSION: u8 = 2;

/// Minimum length in bytes of a fixed RFC 3550 RTP header.
pub const RTP_HEADER_MIN_LEN: usize = 12;

/// Maximum supported ring capacity (`2^14`), keeping all sequence deltas strictly within
/// unambiguous RFC 3550 half-space (`i16`).
pub const MAX_JITTER_CAPACITY: usize = 1 << 14;

/// Maximum backward distance treated as a late packet before triggering a stream resync.
const LATE_WINDOW_FLOOR: usize = 1024;

/// RFC 3550 16-bit sequence-number comparison with wraparound (`0xFFFF -> 0x0000`).
///
/// Returns positive when `seq` is ahead of `expected` (within `1..=32767`), `0` when
/// equal, and negative when `seq` is behind `expected` (within `-32768..=-1`).
#[inline]
pub const fn seq_delta(seq: u16, expected: u16) -> i16 {
    seq.wrapping_sub(expected) as i16
}

/// Errors produced while parsing or constructing an [`RtpHeader`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RtpError {
    /// Input slice is shorter than the 12-byte fixed RTP header.
    Truncated,
    /// RTP version field is not `2`.
    UnsupportedVersion(u8),
    /// Packet is shorter than the CSRC list indicated by `csrc_count`.
    InvalidCsrcBounds,
    /// Header extension flag is set, but extension header or body exceeds packet bounds.
    InvalidExtensionBounds,
    /// Padding flag is set, but padding length is zero or exceeds the payload bounds.
    InvalidPadding,
    /// Payload type exceeds the 7-bit RTP range (`0..=127`).
    InvalidPayloadType(u8),
}

impl fmt::Display for RtpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "truncated RTP header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported RTP version {v}"),
            Self::InvalidCsrcBounds => write!(f, "RTP CSRC list exceeds packet bounds"),
            Self::InvalidExtensionBounds => write!(f, "RTP header extension exceeds packet bounds"),
            Self::InvalidPadding => write!(f, "invalid RTP padding"),
            Self::InvalidPayloadType(pt) => write!(f, "invalid 7-bit RTP payload type {pt}"),
        }
    }
}

/// Parsed or constructed RFC 3550 RTP v2 header.
///
/// All invariant-bearing fields are private and exposed via getters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtpHeader {
    padding: bool,
    extension: bool,
    csrc_count: u8,
    marker: bool,
    payload_type: u8,
    seq: u16,
    timestamp: u32,
    ssrc: u32,
    header_len: usize,
}

impl RtpHeader {
    /// Constructs a minimal 12-byte RTP v2 header.
    ///
    /// Rejects `payload_type > 127` since RTP payload types are 7-bit values.
    pub const fn new(
        payload_type: u8,
        seq: u16,
        timestamp: u32,
        ssrc: u32,
    ) -> Result<Self, RtpError> {
        if payload_type > 0x7F {
            return Err(RtpError::InvalidPayloadType(payload_type));
        }
        Ok(Self {
            padding: false,
            extension: false,
            csrc_count: 0,
            marker: false,
            payload_type,
            seq,
            timestamp,
            ssrc,
            header_len: RTP_HEADER_MIN_LEN,
        })
    }

    /// Sets the RTP marker (`M`) bit on a constructed header.
    #[inline]
    pub const fn with_marker(mut self, marker: bool) -> Self {
        self.marker = marker;
        self
    }

    /// Parses an RTP v2 header from big-endian packet bytes, validating version (`2`),
    /// CSRC list bounds, header extension bounds, and padding bounds.
    pub fn from_be_bytes(bytes: &[u8]) -> Result<Self, RtpError> {
        let (header, _) = Self::parse_packet(bytes)?;
        Ok(header)
    }

    /// Parses an RTP v2 packet into `(header, payload)` with CSRC, extension, and padding
    /// safely stripped and bounds-checked without panics.
    pub fn parse_packet(bytes: &[u8]) -> Result<(Self, &[u8]), RtpError> {
        if bytes.len() < RTP_HEADER_MIN_LEN {
            return Err(RtpError::Truncated);
        }

        let b0 = bytes[0];
        let b1 = bytes[1];
        let version = b0 >> 6;
        if version != RTP_VERSION {
            return Err(RtpError::UnsupportedVersion(version));
        }

        let padding = (b0 & 0x20) != 0;
        let extension = (b0 & 0x10) != 0;
        let csrc_count = b0 & 0x0F;
        let marker = (b1 & 0x80) != 0;
        let payload_type = b1 & 0x7F;
        let seq = u16::from_be_bytes([bytes[2], bytes[3]]);
        let timestamp = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let ssrc = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);

        let csrc_bytes = (csrc_count as usize) * 4;
        let mut offset = RTP_HEADER_MIN_LEN
            .checked_add(csrc_bytes)
            .ok_or(RtpError::InvalidCsrcBounds)?;
        if bytes.len() < offset {
            return Err(RtpError::InvalidCsrcBounds);
        }

        if extension {
            let ext_hdr_end = offset.checked_add(4).ok_or(RtpError::InvalidExtensionBounds)?;
            if bytes.len() < ext_hdr_end {
                return Err(RtpError::InvalidExtensionBounds);
            }
            let ext_words = u16::from_be_bytes([bytes[offset + 2], bytes[offset + 3]]) as usize;
            let ext_bytes = ext_words
                .checked_mul(4)
                .ok_or(RtpError::InvalidExtensionBounds)?;
            offset = ext_hdr_end
                .checked_add(ext_bytes)
                .ok_or(RtpError::InvalidExtensionBounds)?;
            if bytes.len() < offset {
                return Err(RtpError::InvalidExtensionBounds);
            }
        }

        let mut payload_end = bytes.len();
        if padding {
            if payload_end <= offset {
                return Err(RtpError::InvalidPadding);
            }
            let pad_len = bytes[payload_end - 1] as usize;
            if pad_len == 0 {
                return Err(RtpError::InvalidPadding);
            }
            let unpadded = payload_end
                .checked_sub(pad_len)
                .ok_or(RtpError::InvalidPadding)?;
            if unpadded < offset {
                return Err(RtpError::InvalidPadding);
            }
            payload_end = unpadded;
        }

        let header = Self {
            padding,
            extension,
            csrc_count,
            marker,
            payload_type,
            seq,
            timestamp,
            ssrc,
            header_len: offset,
        };
        Ok((header, &bytes[offset..payload_end]))
    }

    /// Serializes the fixed 12-byte RTP header in network byte order (big-endian).
    pub const fn to_be_bytes(&self) -> [u8; RTP_HEADER_MIN_LEN] {
        let b0 = (RTP_VERSION << 6)
            | ((self.padding as u8) << 5)
            | ((self.extension as u8) << 4)
            | (self.csrc_count & 0x0F);
        let b1 = ((self.marker as u8) << 7) | (self.payload_type & 0x7F);
        let seq = self.seq.to_be_bytes();
        let ts = self.timestamp.to_be_bytes();
        let ssrc = self.ssrc.to_be_bytes();
        [
            b0, b1, seq[0], seq[1], ts[0], ts[1], ts[2], ts[3], ssrc[0], ssrc[1], ssrc[2], ssrc[3],
        ]
    }

    /// RTP version (always `2`).
    #[inline]
    pub const fn version(&self) -> u8 {
        RTP_VERSION
    }

    /// Whether the RTP padding bit (`P`) is set.
    #[inline]
    pub const fn padding(&self) -> bool {
        self.padding
    }

    /// Whether the RTP extension bit (`X`) is set.
    #[inline]
    pub const fn extension(&self) -> bool {
        self.extension
    }

    /// Number of 32-bit CSRC identifiers (`0..=15`).
    #[inline]
    pub const fn csrc_count(&self) -> u8 {
        self.csrc_count
    }

    /// Whether the RTP marker bit (`M`) is set.
    #[inline]
    pub const fn marker(&self) -> bool {
        self.marker
    }

    /// 7-bit RTP payload type (`0..=127`).
    #[inline]
    pub const fn payload_type(&self) -> u8 {
        self.payload_type
    }

    /// 16-bit RTP sequence number.
    #[inline]
    pub const fn seq(&self) -> u16 {
        self.seq
    }

    /// 32-bit RTP timestamp.
    #[inline]
    pub const fn timestamp(&self) -> u32 {
        self.timestamp
    }

    /// 32-bit synchronization source identifier.
    #[inline]
    pub const fn ssrc(&self) -> u32 {
        self.ssrc
    }

    /// Total header length in bytes (including CSRC list and any extension header/body).
    #[inline]
    pub const fn header_len(&self) -> usize {
        self.header_len
    }
}

/// Errors returned by [`RtpJitterBuffer`] construction or `push`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JitterError {
    /// Capacity `N` is not a power of two in `2..=16384`.
    InvalidCapacity(usize),
    /// Configured `target_depth` is outside `1..=capacity`.
    InvalidTargetDepth { target_depth: usize, capacity: usize },
    /// Frame payload exceeds `MAX_FRAME`.
    PayloadTooLarge { len: usize, max: usize },
}

impl fmt::Display for JitterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCapacity(n) => {
                write!(f, "jitter buffer capacity {n} must be a power of 2 in 2..=16384")
            }
            Self::InvalidTargetDepth {
                target_depth,
                capacity,
            } => write!(
                f,
                "jitter buffer target_depth {target_depth} must be in 1..={capacity}"
            ),
            Self::PayloadTooLarge { len, max } => {
                write!(f, "payload length {len} exceeds MAX_FRAME {max}")
            }
        }
    }
}

/// Classification of an accepted `push` into [`RtpJitterBuffer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushOutcome {
    /// Packet arrived monotonically at or advancing the stream frontier.
    InOrder,
    /// Packet arrived out of order inside the reorder window and was buffered.
    Reordered,
    /// Packet sequence number was already present in the buffer and was dropped.
    Duplicate,
    /// Packet arrived behind the playout cursor and was dropped.
    Late,
    /// Packet jumped outside the window; the buffer resynced to the new sequence base.
    Resynced,
}

/// Result of popping the next media frame slot from [`RtpJitterBuffer`].
#[derive(Debug, PartialEq, Eq)]
pub enum PopOutcome<'a> {
    /// Next expected frame in sequence order.
    Frame {
        seq: u16,
        timestamp: u32,
        data: &'a [u8],
    },
    /// Gap detected at `missing_seq` once playout delay is satisfied; caller should run PLC.
    PlcConceal { missing_seq: u16 },
    /// Buffer is filling to `target_depth` (or empty); caller should hold/mute playout.
    Buffering,
}

/// Saturating telemetry counters for [`RtpJitterBuffer`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JitterStats {
    pub received: u64,
    pub played: u64,
    pub reordered: u64,
    pub duplicates: u64,
    pub late_dropped: u64,
    pub plc_concealed: u64,
    pub resyncs: u64,
    pub buffered: usize,
}

#[derive(Clone, Copy)]
struct Slot<const MAX_FRAME: usize> {
    occupied: bool,
    seq: u16,
    timestamp: u32,
    len: usize,
    data: [u8; MAX_FRAME],
}

impl<const MAX_FRAME: usize> Slot<MAX_FRAME> {
    const EMPTY: Self = Self {
        occupied: false,
        seq: 0,
        timestamp: 0,
        len: 0,
        data: [0u8; MAX_FRAME],
    };
}

/// Zero-allocation fixed-capacity RTP media packet jitter buffer and reorderer.
///
/// - `N`: ring capacity, which must be a power of 2 in `2..=16384`.
/// - `MAX_FRAME`: maximum payload bytes stored per packet.
pub struct RtpJitterBuffer<const N: usize, const MAX_FRAME: usize> {
    slots: [Slot<MAX_FRAME>; N],
    target_depth: usize,
    initialized: bool,
    next_seq: u16,
    highest_seq: u16,
    can_rewind_start: bool,
    primed: bool,
    buffered: usize,
    received: u64,
    played: u64,
    reordered: u64,
    duplicates: u64,
    late_dropped: u64,
    plc_concealed: u64,
    resyncs: u64,
}

impl<const N: usize, const MAX_FRAME: usize> RtpJitterBuffer<N, MAX_FRAME> {
    /// Compile-time validated constructor enforcing `N >= 2`, `N <= 16384`, `N` power-of-2,
    /// and `1 <= target_depth <= N`.
    pub const fn new(target_depth: usize) -> Self {
        const {
            assert!(
                N >= 2 && N <= MAX_JITTER_CAPACITY && N.is_power_of_two(),
                "RtpJitterBuffer capacity N must be a power of 2 in 2..=16384"
            );
        }
        assert!(
            target_depth >= 1 && target_depth <= N,
            "target_depth must be in 1..=N"
        );
        Self::new_unchecked(target_depth)
    }

    /// Checked runtime constructor returning [`JitterError`] on invalid `N` (including
    /// `N = 0, 1, 3`) or `target_depth` outside `1..=N`.
    pub fn try_new(target_depth: usize) -> Result<Self, JitterError> {
        if N < 2 || N > MAX_JITTER_CAPACITY || !N.is_power_of_two() {
            return Err(JitterError::InvalidCapacity(N));
        }
        if target_depth == 0 || target_depth > N {
            return Err(JitterError::InvalidTargetDepth {
                target_depth,
                capacity: N,
            });
        }
        Ok(Self::new_unchecked(target_depth))
    }

    const fn new_unchecked(target_depth: usize) -> Self {
        Self {
            slots: [Slot::EMPTY; N],
            target_depth,
            initialized: false,
            next_seq: 0,
            highest_seq: 0,
            can_rewind_start: true,
            primed: false,
            buffered: 0,
            received: 0,
            played: 0,
            reordered: 0,
            duplicates: 0,
            late_dropped: 0,
            plc_concealed: 0,
            resyncs: 0,
        }
    }

    /// Ring capacity `N`.
    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Target playout prebuffer depth in packets.
    #[inline]
    pub const fn target_depth(&self) -> usize {
        self.target_depth
    }

    /// Number of packets currently buffered.
    #[inline]
    pub const fn len(&self) -> usize {
        self.buffered
    }

    /// Returns `true` when no packets are buffered.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.buffered == 0
    }

    /// Next sequence number expected for playout, if the stream has been initialized.
    #[inline]
    pub const fn next_seq(&self) -> Option<u16> {
        if self.initialized {
            Some(self.next_seq)
        } else {
            None
        }
    }

    /// Returns a snapshot of saturating jitter-buffer telemetry counters.
    #[inline]
    pub const fn stats(&self) -> JitterStats {
        JitterStats {
            received: self.received,
            played: self.played,
            reordered: self.reordered,
            duplicates: self.duplicates,
            late_dropped: self.late_dropped,
            plc_concealed: self.plc_concealed,
            resyncs: self.resyncs,
            buffered: self.buffered,
        }
    }

    /// Clears all buffered packets and stream cursors while preserving cumulative telemetry
    /// counters except `buffered` (which becomes `0`).
    pub fn reset(&mut self) {
        self.clear_slots();
        self.initialized = false;
        self.next_seq = 0;
        self.highest_seq = 0;
        self.can_rewind_start = true;
        self.primed = false;
    }

    /// Pushes one RTP media payload into the jitter buffer.
    pub fn push(
        &mut self,
        seq: u16,
        timestamp: u32,
        payload: &[u8],
    ) -> Result<PushOutcome, JitterError> {
        if payload.len() > MAX_FRAME {
            return Err(JitterError::PayloadTooLarge {
                len: payload.len(),
                max: MAX_FRAME,
            });
        }

        self.received = self.received.saturating_add(1);

        if !self.initialized {
            self.initialized = true;
            self.next_seq = seq;
            self.highest_seq = seq;
            self.can_rewind_start = true;
            self.write_slot(seq, timestamp, payload);
            self.buffered = 1;
            self.primed = 1 >= self.target_depth;
            return Ok(PushOutcome::InOrder);
        }

        let delta = seq_delta(seq, self.next_seq);

        if delta >= 0 && (delta as usize) < N {
            let idx = self.slot_index(seq);
            if self.slots[idx].occupied {
                self.duplicates = self.duplicates.saturating_add(1);
                return Ok(PushOutcome::Duplicate);
            }

            self.write_slot(seq, timestamp, payload);
            self.buffered = self.buffered.saturating_add(1);
            if self.buffered >= self.target_depth {
                self.primed = true;
            }

            if seq_delta(seq, self.highest_seq) > 0 {
                self.highest_seq = seq;
                return Ok(PushOutcome::InOrder);
            }

            self.reordered = self.reordered.saturating_add(1);
            return Ok(PushOutcome::Reordered);
        }

        if delta < 0 && self.can_rewind_start {
            let span = seq_delta(self.highest_seq, seq);
            if span > 0 && (span as usize) < N {
                self.next_seq = seq;
                self.write_slot(seq, timestamp, payload);
                self.buffered = self.buffered.saturating_add(1);
                if self.buffered >= self.target_depth {
                    self.primed = true;
                }
                self.reordered = self.reordered.saturating_add(1);
                return Ok(PushOutcome::Reordered);
            }
        }

        let late_limit = LATE_WINDOW_FLOOR.max(N).min(MAX_JITTER_CAPACITY);
        if delta < 0 && i32::from(delta) >= -(late_limit as i32) {
            self.late_dropped = self.late_dropped.saturating_add(1);
            return Ok(PushOutcome::Late);
        }

        // Jump beyond the reorder window or far backward restart: resync to `seq`.
        self.clear_slots();
        self.next_seq = seq;
        self.highest_seq = seq;
        self.can_rewind_start = true;
        self.write_slot(seq, timestamp, payload);
        self.buffered = 1;
        self.primed = 1 >= self.target_depth;
        self.resyncs = self.resyncs.saturating_add(1);
        Ok(PushOutcome::Resynced)
    }

    /// Pops the next frame in sequence order, reports a PLC gap once playout delay is
    /// satisfied, or reports [`PopOutcome::Buffering`] while filling `target_depth`.
    pub fn pop_next(&mut self) -> PopOutcome<'_> {
        if !self.initialized || !self.primed || self.buffered == 0 {
            if self.buffered == 0 {
                self.primed = false;
            }
            return PopOutcome::Buffering;
        }

        self.can_rewind_start = false;
        let idx = self.slot_index(self.next_seq);
        if self.slots[idx].occupied && self.slots[idx].seq == self.next_seq {
            let seq = self.slots[idx].seq;
            let timestamp = self.slots[idx].timestamp;
            let len = self.slots[idx].len;
            self.slots[idx].occupied = false;
            self.buffered = self.buffered.saturating_sub(1);
            self.next_seq = self.next_seq.wrapping_add(1);
            self.played = self.played.saturating_add(1);
            if self.buffered == 0 {
                self.primed = false;
            }
            let data = &self.slots[idx].data[..len];
            PopOutcome::Frame {
                seq,
                timestamp,
                data,
            }
        } else {
            let missing_seq = self.next_seq;
            self.next_seq = self.next_seq.wrapping_add(1);
            self.plc_concealed = self.plc_concealed.saturating_add(1);
            PopOutcome::PlcConceal { missing_seq }
        }
    }

    #[inline]
    const fn slot_index(&self, seq: u16) -> usize {
        // Uses `N.wrapping_sub(1)` for generic `N = 0` safety.
        (seq as usize) & N.wrapping_sub(1)
    }

    fn clear_slots(&mut self) {
        for slot in self.slots.iter_mut() {
            slot.occupied = false;
            slot.len = 0;
        }
        self.buffered = 0;
    }

    fn write_slot(&mut self, seq: u16, timestamp: u32, payload: &[u8]) {
        let idx = self.slot_index(seq);
        let slot = &mut self.slots[idx];
        slot.occupied = true;
        slot.seq = seq;
        slot.timestamp = timestamp;
        slot.len = payload.len();
        slot.data[..payload.len()].copy_from_slice(payload);
    }
}
