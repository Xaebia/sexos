// SPDX-License-Identifier: GPL-3.0-only
//! On-device `sex-perf` trace ring and `SXFR` v1 crash flight-recorder commands for Spindle.
//!
//! Pure integer math, zero heap allocations, zero external dependencies, `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use core::fmt::Write as _;

/// Maximum retained boot spans in the bounded on-device ring.
pub const MAX_BOOT_SPANS: usize = 16;
/// Maximum retained IPC latency samples in the bounded on-device ring.
pub const MAX_IPC_SAMPLES: usize = 64;
/// Maximum retained frame timing samples in the bounded on-device ring.
pub const MAX_FRAME_SAMPLES: usize = 64;
/// Maximum retained crash/trace records in the bounded flight recorder ring.
pub const MAX_FLIGHT_RECORDS: usize = 32;

/// 360 Hz frame budget in microseconds (`ceil(1_000_000 / 360)` = `2,778 us`).
pub const BUDGET_360HZ_US: u64 = 2_778;
/// 4K60 frame budget in microseconds (`ceil(1_000_000 / 60)` = `16,667 us`).
pub const BUDGET_4K60_US: u64 = 16_667;

/// `SXFR` v1 binary flight-recorder magic bytes.
pub const SXFR_MAGIC: [u8; 4] = *b"SXFR";
/// `SXFR` v1 binary format version.
pub const SXFR_VERSION: u16 = 1;
/// `SXFR` v1 fixed header length in bytes.
pub const SXFR_HEADER_LEN: usize = 16;
/// `SXFR` v1 fixed encoded record length in bytes.
pub const SXFR_RECORD_LEN: usize = 44;
/// `SXFR` v1 trailing IEEE CRC-32 checksum length in bytes.
pub const SXFR_CRC_LEN: usize = 4;
/// Maximum `SXFR` v1 encoded frame size in bytes (fits comfortably on stack).
pub const SXFR_MAX_FRAME_LEN: usize =
    SXFR_HEADER_LEN + MAX_FLIGHT_RECORDS * SXFR_RECORD_LEN + SXFR_CRC_LEN;

/// Maximum formatted output line width (matches Spindle's `MAX_LINE_BYTES`).
pub const LINE_CAP: usize = 110;

/// Fixed-capacity stack line formatter (zero heap).
struct LineBuf {
    buf: [u8; LINE_CAP],
    len: usize,
}

impl LineBuf {
    const fn new() -> Self {
        Self {
            buf: [0u8; LINE_CAP],
            len: 0,
        }
    }

    fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

impl core::fmt::Write for LineBuf {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let avail = self.buf.len().saturating_sub(self.len);
        let take = s.len().min(avail);
        self.buf[self.len..self.len + take].copy_from_slice(&s.as_bytes()[..take]);
        self.len += take;
        Ok(())
    }
}

macro_rules! emit_fmt {
    ($emit:expr, $($arg:tt)*) => {{
        let mut line = LineBuf::new();
        let _ = write!(&mut line, $($arg)*);
        ($emit)(line.as_bytes());
    }};
}

/// Sanitize an arbitrary byte slice into bounded printable ASCII inside a fixed array.
fn copy_ascii_label<const N: usize>(src: &[u8]) -> ([u8; N], u8) {
    let mut out = [0u8; N];
    let n = src.len().min(N);
    let mut i = 0;
    while i < n {
        let b = src[i];
        out[i] = if (0x20..=0x7E).contains(&b) { b } else { b'?' };
        i += 1;
    }
    (out, n as u8)
}

/// Bounded boot timing span recorded on-device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootSpan {
    pub name: [u8; 24],
    pub name_len: u8,
    pub start_us: u64,
    pub duration_us: u64,
    pub status: u8,
}

impl BootSpan {
    pub const fn empty() -> Self {
        Self {
            name: [0u8; 24],
            name_len: 0,
            start_us: 0,
            duration_us: 0,
            status: 0,
        }
    }

    pub fn new(name: &[u8], start_us: u64, duration_us: u64, status: u8) -> Self {
        let (buf, name_len) = copy_ascii_label::<24>(name);
        Self {
            name: buf,
            name_len,
            start_us,
            duration_us,
            status,
        }
    }

    pub fn name_str(&self) -> &str {
        let n = (self.name_len as usize).min(self.name.len());
        core::str::from_utf8(&self.name[..n]).unwrap_or("?")
    }
}

/// Bounded IPC round-trip latency sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IpcSample {
    pub op: u16,
    pub peer_slot: u16,
    pub latency_us: u64,
}

impl IpcSample {
    pub const fn empty() -> Self {
        Self {
            op: 0,
            peer_slot: 0,
            latency_us: 0,
        }
    }

    pub const fn new(op: u16, peer_slot: u16, latency_us: u64) -> Self {
        Self {
            op,
            peer_slot,
            latency_us,
        }
    }
}

/// Bounded frame render + present timing sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameSample {
    pub frame_seq: u32,
    pub render_us: u32,
    pub present_us: u32,
    pub dropped: bool,
}

impl FrameSample {
    pub const fn empty() -> Self {
        Self {
            frame_seq: 0,
            render_us: 0,
            present_us: 0,
            dropped: false,
        }
    }

    pub const fn new(frame_seq: u32, render_us: u32, present_us: u32, dropped: bool) -> Self {
        Self {
            frame_seq,
            render_us,
            present_us,
            dropped,
        }
    }

    pub const fn total_us(&self) -> u64 {
        self.render_us as u64 + self.present_us as u64
    }
}

/// Exact integer summary percentiles for a set of microsecond samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Percentiles {
    pub count: usize,
    pub min: u64,
    pub p50: u64,
    pub p95: u64,
    pub p99: u64,
    pub max: u64,
    pub avg: u64,
}

/// Pure integer in-place insertion sort + exact percentile calculation.
/// Uses index `((n - 1) * pct) / 100` for `p50`, `p95`, and `p99`.
pub fn compute_percentiles(samples: &mut [u64]) -> Percentiles {
    let n = samples.len();
    if n == 0 {
        return Percentiles::default();
    }
    let mut i = 1;
    while i < n {
        let key = samples[i];
        let mut j = i;
        while j > 0 && samples[j - 1] > key {
            samples[j] = samples[j - 1];
            j -= 1;
        }
        samples[j] = key;
        i += 1;
    }

    let mut sum: u128 = 0;
    let mut k = 0;
    while k < n {
        sum += samples[k] as u128;
        k += 1;
    }

    let p50_idx = ((n - 1) * 50) / 100;
    let p95_idx = ((n - 1) * 95) / 100;
    let p99_idx = ((n - 1) * 99) / 100;
    Percentiles {
        count: n,
        min: samples[0],
        p50: samples[p50_idx],
        p95: samples[p95_idx],
        p99: samples[p99_idx],
        max: samples[n - 1],
        avg: (sum / n as u128) as u64,
    }
}

/// Frame-budget conformance summary for a target frame budget (e.g. 360 Hz or 4K60).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BudgetReport {
    pub budget_us: u64,
    pub total_frames: usize,
    pub within_budget: usize,
    pub over_budget: usize,
    pub dropped_frames: usize,
    pub p99_us: u64,
    /// Positive means headroom under budget; negative means p99 exceeded budget.
    pub headroom_us: i64,
    /// Integer pass ratio in permille (0..=1000).
    pub pass_permille: u32,
}

impl BudgetReport {
    pub fn evaluate(frames: &[FrameSample], budget_us: u64) -> Self {
        let n = frames.len().min(MAX_FRAME_SAMPLES);
        if n == 0 {
            return Self {
                budget_us,
                total_frames: 0,
                within_budget: 0,
                over_budget: 0,
                dropped_frames: 0,
                p99_us: 0,
                headroom_us: budget_us as i64,
                pass_permille: 1000,
            };
        }
        let mut scratch = [0u64; MAX_FRAME_SAMPLES];
        let mut within = 0usize;
        let mut over = 0usize;
        let mut dropped = 0usize;
        let mut i = 0;
        while i < n {
            let f = frames[i];
            let total = f.total_us();
            scratch[i] = total;
            if f.dropped {
                dropped += 1;
            }
            if !f.dropped && total <= budget_us {
                within += 1;
            } else {
                over += 1;
            }
            i += 1;
        }
        let pct = compute_percentiles(&mut scratch[..n]);
        let headroom = if pct.p99 <= budget_us {
            (budget_us - pct.p99) as i64
        } else {
            -((pct.p99 - budget_us).min(i64::MAX as u64) as i64)
        };
        let pass_permille = ((within as u64 * 1000) / n as u64) as u32;
        Self {
            budget_us,
            total_frames: n,
            within_budget: within,
            over_budget: over,
            dropped_frames: dropped,
            p99_us: pct.p99,
            headroom_us: headroom,
            pass_permille,
        }
    }
}

/// Bounded on-device `sex-perf` summary ring (zero heap, `const fn` constructible in BSS).
pub struct PerfSummaryRing {
    boot_spans: [BootSpan; MAX_BOOT_SPANS],
    boot_head: usize,
    boot_len: usize,
    boot_dropped: u32,

    ipc_samples: [IpcSample; MAX_IPC_SAMPLES],
    ipc_head: usize,
    ipc_len: usize,
    ipc_dropped: u32,

    frame_samples: [FrameSample; MAX_FRAME_SAMPLES],
    frame_head: usize,
    frame_len: usize,
    frame_dropped: u32,
}

impl PerfSummaryRing {
    pub const fn new() -> Self {
        Self {
            boot_spans: [BootSpan::empty(); MAX_BOOT_SPANS],
            boot_head: 0,
            boot_len: 0,
            boot_dropped: 0,
            ipc_samples: [IpcSample::empty(); MAX_IPC_SAMPLES],
            ipc_head: 0,
            ipc_len: 0,
            ipc_dropped: 0,
            frame_samples: [FrameSample::empty(); MAX_FRAME_SAMPLES],
            frame_head: 0,
            frame_len: 0,
            frame_dropped: 0,
        }
    }

    pub fn record_boot_span(&mut self, span: BootSpan) {
        self.boot_spans[self.boot_head] = span;
        self.boot_head = (self.boot_head + 1) % MAX_BOOT_SPANS;
        if self.boot_len < MAX_BOOT_SPANS {
            self.boot_len += 1;
        } else {
            self.boot_dropped = self.boot_dropped.saturating_add(1);
        }
    }

    pub fn record_ipc_sample(&mut self, sample: IpcSample) {
        self.ipc_samples[self.ipc_head] = sample;
        self.ipc_head = (self.ipc_head + 1) % MAX_IPC_SAMPLES;
        if self.ipc_len < MAX_IPC_SAMPLES {
            self.ipc_len += 1;
        } else {
            self.ipc_dropped = self.ipc_dropped.saturating_add(1);
        }
    }

    pub fn record_frame_sample(&mut self, sample: FrameSample) {
        self.frame_samples[self.frame_head] = sample;
        self.frame_head = (self.frame_head + 1) % MAX_FRAME_SAMPLES;
        if self.frame_len < MAX_FRAME_SAMPLES {
            self.frame_len += 1;
        } else {
            self.frame_dropped = self.frame_dropped.saturating_add(1);
        }
    }

    pub fn boot_span_count(&self) -> usize {
        self.boot_len
    }

    pub fn ipc_sample_count(&self) -> usize {
        self.ipc_len
    }

    pub fn frame_sample_count(&self) -> usize {
        self.frame_len
    }

    fn boot_span_at(&self, chronological_idx: usize) -> Option<BootSpan> {
        if chronological_idx >= self.boot_len {
            return None;
        }
        let start = (self.boot_head + MAX_BOOT_SPANS - self.boot_len) % MAX_BOOT_SPANS;
        Some(self.boot_spans[(start + chronological_idx) % MAX_BOOT_SPANS])
    }

    fn ipc_sample_at(&self, chronological_idx: usize) -> Option<IpcSample> {
        if chronological_idx >= self.ipc_len {
            return None;
        }
        let start = (self.ipc_head + MAX_IPC_SAMPLES - self.ipc_len) % MAX_IPC_SAMPLES;
        Some(self.ipc_samples[(start + chronological_idx) % MAX_IPC_SAMPLES])
    }

    fn frame_sample_at(&self, chronological_idx: usize) -> Option<FrameSample> {
        if chronological_idx >= self.frame_len {
            return None;
        }
        let start = (self.frame_head + MAX_FRAME_SAMPLES - self.frame_len) % MAX_FRAME_SAMPLES;
        Some(self.frame_samples[(start + chronological_idx) % MAX_FRAME_SAMPLES])
    }

    pub fn total_boot_us(&self) -> u64 {
        let mut total = 0u64;
        let mut i = 0;
        while i < self.boot_len {
            if let Some(span) = self.boot_span_at(i) {
                total = total.saturating_add(span.duration_us);
            }
            i += 1;
        }
        total
    }

    pub fn ipc_percentiles(&self) -> Percentiles {
        let mut scratch = [0u64; MAX_IPC_SAMPLES];
        let mut i = 0;
        while i < self.ipc_len {
            if let Some(s) = self.ipc_sample_at(i) {
                scratch[i] = s.latency_us;
            }
            i += 1;
        }
        compute_percentiles(&mut scratch[..self.ipc_len])
    }

    pub fn frame_percentiles(&self) -> Percentiles {
        let mut scratch = [0u64; MAX_FRAME_SAMPLES];
        let mut i = 0;
        while i < self.frame_len {
            if let Some(f) = self.frame_sample_at(i) {
                scratch[i] = f.total_us();
            }
            i += 1;
        }
        compute_percentiles(&mut scratch[..self.frame_len])
    }

    pub fn budget_report(&self, budget_us: u64) -> BudgetReport {
        let mut ordered = [FrameSample::empty(); MAX_FRAME_SAMPLES];
        let mut i = 0;
        while i < self.frame_len {
            if let Some(f) = self.frame_sample_at(i) {
                ordered[i] = f;
            }
            i += 1;
        }
        BudgetReport::evaluate(&ordered[..self.frame_len], budget_us)
    }

    pub fn budget_360hz(&self) -> BudgetReport {
        self.budget_report(BUDGET_360HZ_US)
    }

    pub fn budget_4k60(&self) -> BudgetReport {
        self.budget_report(BUDGET_4K60_US)
    }
}

/// IEEE 802.3 CRC-32 (`0xEDB8_8320` reflected polynomial), pure integer and `no_std`.
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    let mut i = 0;
    while i < data.len() {
        crc ^= data[i] as u32;
        let mut bit = 0;
        while bit < 8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
            bit += 1;
        }
        i += 1;
    }
    !crc
}

/// Compact flight-recorder event classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FlightEventKind {
    Marker = 0,
    Panic = 1,
    Fault = 2,
    Watchdog = 3,
    IpcTimeout = 4,
    Restart = 5,
}

impl FlightEventKind {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Marker),
            1 => Some(Self::Panic),
            2 => Some(Self::Fault),
            3 => Some(Self::Watchdog),
            4 => Some(Self::IpcTimeout),
            5 => Some(Self::Restart),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Marker => "marker",
            Self::Panic => "panic",
            Self::Fault => "fault",
            Self::Watchdog => "watchdog",
            Self::IpcTimeout => "ipc_timeout",
            Self::Restart => "restart",
        }
    }
}

/// Single fixed-size crash/trace record stored in `FlightRecorderRing` and serialized into `SXFR` v1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlightRecord {
    pub seq: u32,
    pub timestamp_us: u64,
    pub server_id: u16,
    pub kind: FlightEventKind,
    pub code: u32,
    pub detail: [u8; 24],
    pub detail_len: u8,
}

impl FlightRecord {
    pub const fn empty() -> Self {
        Self {
            seq: 0,
            timestamp_us: 0,
            server_id: 0,
            kind: FlightEventKind::Marker,
            code: 0,
            detail: [0u8; 24],
            detail_len: 0,
        }
    }

    pub fn new(
        seq: u32,
        timestamp_us: u64,
        server_id: u16,
        kind: FlightEventKind,
        code: u32,
        detail: &[u8],
    ) -> Self {
        let (buf, detail_len) = copy_ascii_label::<24>(detail);
        Self {
            seq,
            timestamp_us,
            server_id,
            kind,
            code,
            detail: buf,
            detail_len,
        }
    }

    pub fn detail_str(&self) -> &str {
        let n = (self.detail_len as usize).min(self.detail.len());
        core::str::from_utf8(&self.detail[..n]).unwrap_or("?")
    }

    fn encode_into(&self, dst: &mut [u8]) {
        dst[0..4].copy_from_slice(&self.seq.to_le_bytes());
        dst[4..12].copy_from_slice(&self.timestamp_us.to_le_bytes());
        dst[12..14].copy_from_slice(&self.server_id.to_le_bytes());
        dst[14] = self.kind as u8;
        dst[15] = self.detail_len.min(24);
        dst[16..20].copy_from_slice(&self.code.to_le_bytes());
        dst[20..44].copy_from_slice(&self.detail);
    }
}

/// Verified `SXFR` v1 flight-recorder frame summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SxfrSummary {
    pub version: u16,
    pub record_count: u16,
    pub dropped_count: u32,
    pub payload_len: u32,
    pub crc32: u32,
    pub last_seq: u32,
    pub last_server_id: u16,
    pub last_kind: FlightEventKind,
}

/// Errors returned when validating an `SXFR` v1 flight-recorder frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SxfrError {
    Truncated,
    BadMagic,
    UnsupportedVersion(u16),
    LengthMismatch,
    BadRecordKind(u8),
    BadDetailLen(u8),
    CrcMismatch { expected: u32, actual: u32 },
}

/// Bounded on-device crash/trace flight-recorder ring.
pub struct FlightRecorderRing {
    records: [FlightRecord; MAX_FLIGHT_RECORDS],
    head: usize,
    len: usize,
    next_seq: u32,
    dropped: u32,
}

impl FlightRecorderRing {
    pub const fn new() -> Self {
        Self {
            records: [FlightRecord::empty(); MAX_FLIGHT_RECORDS],
            head: 0,
            len: 0,
            next_seq: 1,
            dropped: 0,
        }
    }

    pub fn push(
        &mut self,
        timestamp_us: u64,
        server_id: u16,
        kind: FlightEventKind,
        code: u32,
        detail: &[u8],
    ) -> u32 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        let rec = FlightRecord::new(seq, timestamp_us, server_id, kind, code, detail);
        self.records[self.head] = rec;
        self.head = (self.head + 1) % MAX_FLIGHT_RECORDS;
        if self.len < MAX_FLIGHT_RECORDS {
            self.len += 1;
        } else {
            self.dropped = self.dropped.saturating_add(1);
        }
        seq
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn dropped(&self) -> u32 {
        self.dropped
    }

    pub fn record_at(&self, chronological_idx: usize) -> Option<FlightRecord> {
        if chronological_idx >= self.len {
            return None;
        }
        let start = (self.head + MAX_FLIGHT_RECORDS - self.len) % MAX_FLIGHT_RECORDS;
        Some(self.records[(start + chronological_idx) % MAX_FLIGHT_RECORDS])
    }

    /// Encode the current ring into a self-verifying `SXFR` v1 binary frame with IEEE CRC-32.
    pub fn encode_sxfr_v1(&self, out: &mut [u8]) -> Option<usize> {
        let payload_len = self.len.checked_mul(SXFR_RECORD_LEN)?;
        let total_len = SXFR_HEADER_LEN
            .checked_add(payload_len)?
            .checked_add(SXFR_CRC_LEN)?;
        if out.len() < total_len {
            return None;
        }

        out[0..4].copy_from_slice(&SXFR_MAGIC);
        out[4..6].copy_from_slice(&SXFR_VERSION.to_le_bytes());
        out[6..8].copy_from_slice(&(self.len as u16).to_le_bytes());
        out[8..12].copy_from_slice(&self.dropped.to_le_bytes());
        out[12..16].copy_from_slice(&(payload_len as u32).to_le_bytes());

        let mut i = 0;
        while i < self.len {
            if let Some(rec) = self.record_at(i) {
                let off = SXFR_HEADER_LEN + i * SXFR_RECORD_LEN;
                rec.encode_into(&mut out[off..off + SXFR_RECORD_LEN]);
            }
            i += 1;
        }

        let crc_off = SXFR_HEADER_LEN + payload_len;
        let crc = crc32_ieee(&out[..crc_off]);
        out[crc_off..crc_off + SXFR_CRC_LEN].copy_from_slice(&crc.to_le_bytes());
        Some(total_len)
    }
}

fn read_u16_le(bytes: &[u8]) -> u16 {
    u16::from_le_bytes([bytes[0], bytes[1]])
}

fn read_u32_le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Verify an `SXFR` v1 binary flight-recorder frame (header, bounds, record tags, and CRC-32).
pub fn verify_sxfr_v1(bytes: &[u8]) -> Result<SxfrSummary, SxfrError> {
    if bytes.len() < SXFR_HEADER_LEN + SXFR_CRC_LEN {
        return Err(SxfrError::Truncated);
    }
    if bytes[0..4] != SXFR_MAGIC {
        return Err(SxfrError::BadMagic);
    }
    let version = read_u16_le(&bytes[4..6]);
    if version != SXFR_VERSION {
        return Err(SxfrError::UnsupportedVersion(version));
    }
    let record_count = read_u16_le(&bytes[6..8]);
    let dropped_count = read_u32_le(&bytes[8..12]);
    let payload_len = read_u32_le(&bytes[12..16]);

    let expected_payload = (record_count as usize).saturating_mul(SXFR_RECORD_LEN);
    if payload_len as usize != expected_payload {
        return Err(SxfrError::LengthMismatch);
    }
    let expected_total = SXFR_HEADER_LEN
        .saturating_add(expected_payload)
        .saturating_add(SXFR_CRC_LEN);
    if bytes.len() != expected_total {
        return Err(SxfrError::LengthMismatch);
    }

    let crc_off = SXFR_HEADER_LEN + expected_payload;
    let expected_crc = read_u32_le(&bytes[crc_off..crc_off + SXFR_CRC_LEN]);
    let actual_crc = crc32_ieee(&bytes[..crc_off]);
    if expected_crc != actual_crc {
        return Err(SxfrError::CrcMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }

    let mut last_seq = 0u32;
    let mut last_server_id = 0u16;
    let mut last_kind = FlightEventKind::Marker;

    let mut i = 0usize;
    while i < record_count as usize {
        let off = SXFR_HEADER_LEN + i * SXFR_RECORD_LEN;
        let rec = &bytes[off..off + SXFR_RECORD_LEN];
        let kind_raw = rec[14];
        let kind = FlightEventKind::from_u8(kind_raw).ok_or(SxfrError::BadRecordKind(kind_raw))?;
        let detail_len = rec[15];
        if detail_len > 24 {
            return Err(SxfrError::BadDetailLen(detail_len));
        }
        last_seq = read_u32_le(&rec[0..4]);
        last_server_id = read_u16_le(&rec[12..14]);
        last_kind = kind;
        i += 1;
    }

    Ok(SxfrSummary {
        version,
        record_count,
        dropped_count,
        payload_len,
        crc32: actual_crc,
        last_seq,
        last_server_id,
        last_kind,
    })
}

fn trim_ascii(mut s: &[u8]) -> &[u8] {
    while let [b' ' | b'\t', rest @ ..] = s {
        s = rest;
    }
    while let [rest @ .., b' ' | b'\t'] = s {
        s = rest;
    }
    s
}

fn first_word(s: &[u8]) -> &[u8] {
    let s = trim_ascii(s);
    let mut i = 0;
    while i < s.len() && !s[i].is_ascii_whitespace() {
        i += 1;
    }
    &s[..i]
}

fn format_budget_line(label: &str, rep: BudgetReport, emit: &mut impl FnMut(&[u8])) {
    let whole_pct = rep.pass_permille / 10;
    let tenths_pct = rep.pass_permille % 10;
    if rep.headroom_us >= 0 {
        emit_fmt!(
            emit,
            "  {} ({}us): pass={}/{} ({}.{}%) p99={}us headroom=+{}us drop={}",
            label,
            rep.budget_us,
            rep.within_budget,
            rep.total_frames,
            whole_pct,
            tenths_pct,
            rep.p99_us,
            rep.headroom_us,
            rep.dropped_frames
        );
    } else {
        let overrun = rep.headroom_us.unsigned_abs();
        emit_fmt!(
            emit,
            "  {} ({}us): pass={}/{} ({}.{}%) p99={}us overrun=-{}us drop={}",
            label,
            rep.budget_us,
            rep.within_budget,
            rep.total_frames,
            whole_pct,
            tenths_pct,
            rep.p99_us,
            overrun,
            rep.dropped_frames
        );
    }
}

/// Dispatch Spindle `perf [status|boot|ipc|frame]` commands.
pub fn dispatch_perf(args: &[u8], ring: &PerfSummaryRing, emit: &mut impl FnMut(&[u8])) {
    let sub = first_word(args);
    match sub {
        b"" | b"status" => {
            let boot_us = ring.total_boot_us();
            let ipc = ring.ipc_percentiles();
            let frame = ring.frame_percentiles();
            let b360 = ring.budget_360hz();
            let b4k = ring.budget_4k60();
            emit_fmt!(
                emit,
                "perf: boot_spans={} ({}us) ipc_n={} frame_n={}",
                ring.boot_span_count(),
                boot_us,
                ipc.count,
                frame.count
            );
            emit_fmt!(
                emit,
                "  ipc(us):   p50={} p95={} p99={} max={} avg={}",
                ipc.p50,
                ipc.p95,
                ipc.p99,
                ipc.max,
                ipc.avg
            );
            emit_fmt!(
                emit,
                "  frame(us): p50={} p95={} p99={} max={} avg={}",
                frame.p50,
                frame.p95,
                frame.p99,
                frame.max,
                frame.avg
            );
            format_budget_line("360Hz", b360, emit);
            format_budget_line("4K60 ", b4k, emit);
        }
        b"boot" => {
            let n = ring.boot_span_count();
            let total = ring.total_boot_us();
            emit_fmt!(
                emit,
                "perf boot: spans={} total={}us ({}.{}ms) dropped={}",
                n,
                total,
                total / 1000,
                (total % 1000) / 100,
                ring.boot_dropped
            );
            if n == 0 {
                emit(b"  (no boot spans recorded)");
                return;
            }
            let mut i = 0;
            while i < n {
                if let Some(span) = ring.boot_span_at(i) {
                    emit_fmt!(
                        emit,
                        "  [{}] {} start={}us dur={}us status={}",
                        i,
                        span.name_str(),
                        span.start_us,
                        span.duration_us,
                        span.status
                    );
                }
                i += 1;
            }
        }
        b"ipc" => {
            let pct = ring.ipc_percentiles();
            emit_fmt!(
                emit,
                "perf ipc: n={} dropped={} min={} p50={} p95={} p99={} max={} avg={} (us)",
                pct.count,
                ring.ipc_dropped,
                pct.min,
                pct.p50,
                pct.p95,
                pct.p99,
                pct.max,
                pct.avg
            );
            let n = ring.ipc_sample_count();
            if n == 0 {
                emit(b"  (no ipc samples recorded)");
                return;
            }
            let show_from = n.saturating_sub(6);
            let mut i = show_from;
            while i < n {
                if let Some(s) = ring.ipc_sample_at(i) {
                    emit_fmt!(
                        emit,
                        "  sample[{}] op=0x{:04x} peer={} lat={}us",
                        i,
                        s.op,
                        s.peer_slot,
                        s.latency_us
                    );
                }
                i += 1;
            }
        }
        b"frame" | b"frames" => {
            let pct = ring.frame_percentiles();
            emit_fmt!(
                emit,
                "perf frame: n={} dropped_ring={} p50={} p95={} p99={} max={} avg={} (us)",
                pct.count,
                ring.frame_dropped,
                pct.p50,
                pct.p95,
                pct.p99,
                pct.max,
                pct.avg
            );
            format_budget_line("360Hz", ring.budget_360hz(), emit);
            format_budget_line("4K60 ", ring.budget_4k60(), emit);
        }
        _ => {
            emit(b"usage: perf [status|boot|ipc|frame]");
        }
    }
}

/// Dispatch Spindle `flight [dump|status]` commands with live `SXFR` v1 CRC-32 verification.
pub fn dispatch_flight(args: &[u8], ring: &FlightRecorderRing, emit: &mut impl FnMut(&[u8])) {
    let sub = first_word(args);
    match sub {
        b"" | b"dump" | b"status" => {
            let mut frame = [0u8; SXFR_MAX_FRAME_LEN];
            match ring.encode_sxfr_v1(&mut frame) {
                Some(len) => match verify_sxfr_v1(&frame[..len]) {
                    Ok(summary) => {
                        emit_fmt!(
                            emit,
                            "flight: SXFR v{} ok=1 records={} dropped={} bytes={} crc32=0x{:08x}",
                            summary.version,
                            summary.record_count,
                            summary.dropped_count,
                            len,
                            summary.crc32
                        );
                        if sub == b"status" {
                            if summary.record_count > 0 {
                                emit_fmt!(
                                    emit,
                                    "  latest: seq={} srv={} kind={}",
                                    summary.last_seq,
                                    summary.last_server_id,
                                    summary.last_kind.as_str()
                                );
                            }
                            return;
                        }
                        if ring.is_empty() {
                            emit(b"  (flight recorder ring empty)");
                            return;
                        }
                        let n = ring.len();
                        let show_from = n.saturating_sub(8);
                        let mut i = show_from;
                        while i < n {
                            if let Some(rec) = ring.record_at(i) {
                                emit_fmt!(
                                    emit,
                                    "  #{} t={}us srv={} {} code=0x{:x} {}",
                                    rec.seq,
                                    rec.timestamp_us,
                                    rec.server_id,
                                    rec.kind.as_str(),
                                    rec.code,
                                    rec.detail_str()
                                );
                            }
                            i += 1;
                        }
                    }
                    Err(_) => {
                        emit(b"flight: SXFR v1 verification failed");
                    }
                },
                None => {
                    emit(b"flight: SXFR v1 encode buffer overflow");
                }
            }
        }
        _ => {
            emit(b"usage: flight [dump|status]");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect_lines(f: impl FnOnce(&mut dyn FnMut(&[u8]))) -> Vec<String> {
        let mut out = Vec::new();
        let mut push = |line: &[u8]| {
            out.push(String::from_utf8_lossy(line).into_owned());
        };
        f(&mut push);
        out
    }

    #[test]
    fn crc32_ieee_standard_check_value() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_ieee(b""), 0x0000_0000);
    }

    #[test]
    fn percentiles_empty_and_single() {
        assert_eq!(compute_percentiles(&mut []), Percentiles::default());
        let mut one = [42u64];
        let p = compute_percentiles(&mut one);
        assert_eq!(
            p,
            Percentiles {
                count: 1,
                min: 42,
                p50: 42,
                p95: 42,
                p99: 42,
                max: 42,
                avg: 42,
            }
        );
    }

    #[test]
    fn percentiles_exact_p50_p95_p99_unsorted() {
        let mut samples = [0u64; 100];
        for i in 0..100 {
            samples[i] = (100 - i) as u64 * 10;
        }
        let p = compute_percentiles(&mut samples);
        assert_eq!(p.count, 100);
        assert_eq!(p.min, 10);
        assert_eq!(p.p50, 500);
        assert_eq!(p.p95, 950);
        assert_eq!(p.p99, 990);
        assert_eq!(p.max, 1000);
        assert_eq!(p.avg, 505);
    }

    #[test]
    fn percentiles_large_values_no_overflow() {
        let mut samples = [u64::MAX - 10, u64::MAX - 2, u64::MAX - 6];
        let p = compute_percentiles(&mut samples);
        assert_eq!(p.min, u64::MAX - 10);
        assert_eq!(p.p50, u64::MAX - 6);
        assert_eq!(p.max, u64::MAX - 2);
        assert_eq!(p.avg, u64::MAX - 6);
    }

    #[test]
    fn perf_ring_boot_spans_wrap_and_total() {
        let mut ring = PerfSummaryRing::new();
        for i in 0..(MAX_BOOT_SPANS + 4) {
            ring.record_boot_span(BootSpan::new(b"stage", i as u64 * 100, 100, 0));
        }
        assert_eq!(ring.boot_span_count(), MAX_BOOT_SPANS);
        assert_eq!(ring.boot_dropped, 4);
        assert_eq!(ring.total_boot_us(), MAX_BOOT_SPANS as u64 * 100);
    }

    #[test]
    fn perf_ring_ipc_samples_wrap_and_percentiles() {
        let mut ring = PerfSummaryRing::new();
        for i in 0..(MAX_IPC_SAMPLES + 10) {
            ring.record_ipc_sample(IpcSample::new(0x42, 5, (i as u64 + 1) * 5));
        }
        assert_eq!(ring.ipc_sample_count(), MAX_IPC_SAMPLES);
        assert_eq!(ring.ipc_dropped, 10);
        let pct = ring.ipc_percentiles();
        assert_eq!(pct.count, MAX_IPC_SAMPLES);
        assert_eq!(pct.min, 55);
        assert_eq!(pct.max, (MAX_IPC_SAMPLES + 10) as u64 * 5);
        assert!(pct.p50 <= pct.p95 && pct.p95 <= pct.p99);
    }

    #[test]
    fn perf_ring_frame_budget_360hz_all_pass() {
        let mut ring = PerfSummaryRing::new();
        for seq in 0..20 {
            ring.record_frame_sample(FrameSample::new(seq, 1_500, 700, false));
        }
        let b360 = ring.budget_360hz();
        assert_eq!(b360.budget_us, BUDGET_360HZ_US);
        assert_eq!(b360.total_frames, 20);
        assert_eq!(b360.within_budget, 20);
        assert_eq!(b360.over_budget, 0);
        assert_eq!(b360.p99_us, 2_200);
        assert_eq!(b360.headroom_us, (BUDGET_360HZ_US - 2_200) as i64);
        assert_eq!(b360.pass_permille, 1000);
    }

    #[test]
    fn perf_ring_frame_budget_360hz_overrun_and_4k60_pass() {
        let mut ring = PerfSummaryRing::new();
        for seq in 0..10 {
            ring.record_frame_sample(FrameSample::new(seq, 3_000, 1_000, false));
        }
        let b360 = ring.budget_360hz();
        let b4k = ring.budget_4k60();
        assert_eq!(b360.within_budget, 0);
        assert_eq!(b360.over_budget, 10);
        assert_eq!(b360.headroom_us, -((4_000 - BUDGET_360HZ_US) as i64));
        assert_eq!(b360.pass_permille, 0);

        assert_eq!(b4k.budget_us, BUDGET_4K60_US);
        assert_eq!(b4k.within_budget, 10);
        assert_eq!(b4k.over_budget, 0);
        assert_eq!(b4k.headroom_us, (BUDGET_4K60_US - 4_000) as i64);
        assert_eq!(b4k.pass_permille, 1000);
    }

    #[test]
    fn perf_ring_frame_budget_4k60_overrun_and_drops() {
        let mut ring = PerfSummaryRing::new();
        ring.record_frame_sample(FrameSample::new(1, 10_000, 5_000, false));
        ring.record_frame_sample(FrameSample::new(2, 12_000, 6_000, false));
        ring.record_frame_sample(FrameSample::new(3, 1_000, 500, true));
        ring.record_frame_sample(FrameSample::new(4, 8_000, 4_000, false));
        let b4k = ring.budget_4k60();
        assert_eq!(b4k.total_frames, 4);
        assert_eq!(b4k.within_budget, 2);
        assert_eq!(b4k.over_budget, 2);
        assert_eq!(b4k.dropped_frames, 1);
        assert_eq!(b4k.pass_permille, 500);
    }

    #[test]
    fn flight_ring_push_wrap_and_dropped_counter() {
        let mut ring = FlightRecorderRing::new();
        for i in 0..(MAX_FLIGHT_RECORDS + 5) {
            let seq = ring.push(
                i as u64 * 1000,
                7,
                FlightEventKind::Marker,
                i as u32,
                b"tick",
            );
            assert_eq!(seq, (i + 1) as u32);
        }
        assert_eq!(ring.len(), MAX_FLIGHT_RECORDS);
        assert_eq!(ring.dropped(), 5);
        assert_eq!(ring.record_at(0).unwrap().seq, 6);
        assert_eq!(
            ring.record_at(MAX_FLIGHT_RECORDS - 1).unwrap().seq,
            (MAX_FLIGHT_RECORDS + 5) as u32
        );
    }

    #[test]
    fn sxfr_v1_encode_and_verify_roundtrip() {
        let mut ring = FlightRecorderRing::new();
        ring.push(10_000, 5, FlightEventKind::Marker, 0, b"display-up");
        ring.push(25_500, 9, FlightEventKind::Panic, 0xDEAD, b"ring-full");
        let mut buf = [0u8; SXFR_MAX_FRAME_LEN];
        let len = ring.encode_sxfr_v1(&mut buf).unwrap();
        assert_eq!(len, SXFR_HEADER_LEN + 2 * SXFR_RECORD_LEN + SXFR_CRC_LEN);

        let summary = verify_sxfr_v1(&buf[..len]).unwrap();
        assert_eq!(summary.version, SXFR_VERSION);
        assert_eq!(summary.record_count, 2);
        assert_eq!(summary.dropped_count, 0);
        assert_eq!(summary.payload_len, (2 * SXFR_RECORD_LEN) as u32);
        assert_eq!(summary.last_seq, 2);
        assert_eq!(summary.last_server_id, 9);
        assert_eq!(summary.last_kind, FlightEventKind::Panic);
    }

    #[test]
    fn sxfr_v1_rejects_bad_magic() {
        let ring = FlightRecorderRing::new();
        let mut buf = [0u8; SXFR_MAX_FRAME_LEN];
        let len = ring.encode_sxfr_v1(&mut buf).unwrap();
        buf[0] = b'X';
        assert_eq!(verify_sxfr_v1(&buf[..len]), Err(SxfrError::BadMagic));
    }

    #[test]
    fn sxfr_v1_rejects_unsupported_version() {
        let ring = FlightRecorderRing::new();
        let mut buf = [0u8; SXFR_MAX_FRAME_LEN];
        let len = ring.encode_sxfr_v1(&mut buf).unwrap();
        buf[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert_eq!(
            verify_sxfr_v1(&buf[..len]),
            Err(SxfrError::UnsupportedVersion(2))
        );
    }

    #[test]
    fn sxfr_v1_rejects_corrupted_crc() {
        let mut ring = FlightRecorderRing::new();
        ring.push(1234, 3, FlightEventKind::Fault, 14, b"page-fault");
        let mut buf = [0u8; SXFR_MAX_FRAME_LEN];
        let len = ring.encode_sxfr_v1(&mut buf).unwrap();
        buf[SXFR_HEADER_LEN + 2] ^= 0xFF;
        assert!(matches!(
            verify_sxfr_v1(&buf[..len]),
            Err(SxfrError::CrcMismatch { .. })
        ));
    }

    #[test]
    fn sxfr_v1_rejects_truncated_and_length_mismatch() {
        assert_eq!(verify_sxfr_v1(&[0u8; 8]), Err(SxfrError::Truncated));

        let mut ring = FlightRecorderRing::new();
        ring.push(555, 2, FlightEventKind::Watchdog, 1, b"stall");
        let mut buf = [0u8; SXFR_MAX_FRAME_LEN];
        let len = ring.encode_sxfr_v1(&mut buf).unwrap();
        assert_eq!(verify_sxfr_v1(&buf[..len - 1]), Err(SxfrError::LengthMismatch));
    }

    #[test]
    fn dispatch_perf_status_boot_ipc_frame_and_usage() {
        let mut ring = PerfSummaryRing::new();
        ring.record_boot_span(BootSpan::new(b"kernel", 0, 12_500, 0));
        ring.record_ipc_sample(IpcSample::new(0xEC, 5, 42));
        ring.record_frame_sample(FrameSample::new(1, 1_800, 400, false));

        let status = collect_lines(|emit| dispatch_perf(b"status", &ring, &mut |l| emit(l)));
        assert!(status.iter().any(|l| l.contains("boot_spans=1")));
        assert!(status.iter().any(|l| l.contains("360Hz (2778us)")));
        assert!(status.iter().any(|l| l.contains("4K60  (16667us)")));

        let boot = collect_lines(|emit| dispatch_perf(b"boot", &ring, &mut |l| emit(l)));
        assert!(boot.iter().any(|l| l.contains("kernel")));

        let ipc = collect_lines(|emit| dispatch_perf(b"ipc", &ring, &mut |l| emit(l)));
        assert!(ipc.iter().any(|l| l.contains("op=0x00ec")));

        let frame = collect_lines(|emit| dispatch_perf(b"frame", &ring, &mut |l| emit(l)));
        assert!(frame.iter().any(|l| l.contains("headroom=+578us")));

        let usage = collect_lines(|emit| dispatch_perf(b"bogus", &ring, &mut |l| emit(l)));
        assert_eq!(usage, vec!["usage: perf [status|boot|ipc|frame]"]);
    }

    #[test]
    fn dispatch_flight_dump_status_and_usage() {
        let mut ring = FlightRecorderRing::new();
        ring.push(42_000, 12, FlightEventKind::Restart, 0, b"spindle-init");

        let dump = collect_lines(|emit| dispatch_flight(b"dump", &ring, &mut |l| emit(l)));
        assert!(dump[0].contains("SXFR v1 ok=1 records=1"));
        assert!(dump.iter().any(|l| l.contains("spindle-init")));

        let status = collect_lines(|emit| dispatch_flight(b"status", &ring, &mut |l| emit(l)));
        assert_eq!(status.len(), 2);
        assert!(status[1].contains("latest: seq=1 srv=12 kind=restart"));

        let usage = collect_lines(|emit| dispatch_flight(b"bogus", &ring, &mut |l| emit(l)));
        assert_eq!(usage, vec!["usage: flight [dump|status]"]);
    }
}
