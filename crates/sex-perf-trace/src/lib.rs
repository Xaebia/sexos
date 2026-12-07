//! On-device `sex-perf` PMU profiler ring buffer, exact integer percentile engine,
//! boot critical-path waterfall analyzer, and compact `SXPT` v1 binary trace exporter.
//!
//! Aligned with SexOS's real boot-cost counters (`kernel/src/boot_cost.rs`) and x17
//! hardware scoreboard targets (`docs/perf/SCOREBOARD.md`):
//! - OS boot to desktop: `5,207 ms` baseline -> `< 1,500 ms` target
//! - Cross-PD IPC round trip (`pdx102`): `2,066 ns` baseline -> `200-400 ns` target
//! - Compositor frame time: `7,000 us` baseline -> `2,778 us` (360 Hz) / `16,667 us` (4K60)
//!
//! Design constraints:
//! - `#![no_std]` + `alloc`
//! - `#![forbid(unsafe_code)]`
//! - Zero external dependencies
//! - Pure integer arithmetic (`+soft-float` safe; no `f32`/`f64`)

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

/// Fixed capacity of [`PerfTraceRing`].
pub const RING_CAPACITY: usize = 1024;

/// Binary trace wire magic (`SXPT` = SexOS Performance Trace).
pub const SXPT_MAGIC: [u8; 4] = *b"SXPT";

/// Binary trace wire format version 1.
pub const SXPT_VERSION: u16 = 1;

/// Flag bit indicating a trailing IEEE 802.3 CRC32 seal.
pub const SXPT_FLAG_CRC32: u16 = 0x0001;

/// SXPT v1 header length in bytes.
pub const SXPT_HEADER_LEN: usize = 24;

/// SXPT v1 CRC32 trailer length in bytes.
pub const SXPT_TRAILER_LEN: usize = 4;

/// Target OS boot time to first desktop pixels (`1.5 s` = `1,500,000 us`).
pub const TARGET_BOOT_US: u64 = 1_500_000;

/// Recorded x17 OS boot baseline from `docs/perf/SCOREBOARD.md` (`5,207 ms`).
pub const BASELINE_X17_BOOT_US: u64 = 5_207_000;

/// Target IPC latency lower bound (`200 ns`).
pub const TARGET_IPC_NS_MIN: u64 = 200;

/// Target IPC latency upper bound (`400 ns`).
pub const TARGET_IPC_NS_MAX: u64 = 400;

/// Recorded x17 cross-PD IPC round-trip baseline (`2,066 ns`).
pub const BASELINE_X17_IPC_NS: u64 = 2_066;

/// Frame budget for 360 Hz refresh (`1_000_000 / 360` rounded up = `2,778 us`).
pub const TARGET_FRAME_360HZ_US: u64 = 2_778;

/// Frame budget for 4K60 HDMI refresh (`1_000_000 / 60` rounded up = `16,667 us`).
pub const TARGET_FRAME_4K60_US: u64 = 16_667;

/// Recorded x17 desktop frame p50 baseline (`7 ms` = `7,000 us`).
pub const BASELINE_X17_FRAME_US: u64 = 7_000;

/// Well-known SexOS boot service identifiers aligned with `scripts/boot_time_gate.py`.
pub mod service_id {
    pub const KERNEL: u32 = 1;
    pub const SEXDISPLAY: u32 = 2;
    pub const SILK_SHELL: u32 = 3;
    pub const SEXINPUT: u32 = 4;
    pub const SEXACPI: u32 = 5;
    pub const SEXBELL: u32 = 6;
    pub const SEXUSB: u32 = 7;
    pub const SEXDRIVE: u32 = 8;
    pub const SEXFILES: u32 = 9;
    pub const BOOT_PROGRAM: u32 = 10;
    pub const LINEN_DESKTOP: u32 = 11;

    /// Returns the canonical name for well-known SexOS boot services.
    pub const fn name(id: u32) -> &'static str {
        match id {
            KERNEL => "kernel",
            SEXDISPLAY => "sexdisplay",
            SILK_SHELL => "silk-shell",
            SEXINPUT => "sexinput",
            SEXACPI => "sexacpi",
            SEXBELL => "sexbell",
            SEXUSB => "sexusb",
            SEXDRIVE => "sexdrive",
            SEXFILES => "sexfiles",
            BOOT_PROGRAM => "boot-program",
            LINEN_DESKTOP => "linen-desktop",
            _ => "unknown",
        }
    }
}

/// Mirror of `kernel::boot_cost::Bucket` (`kernel/src/boot_cost.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum KernelBootBucket {
    Spawn = 0,
    Zero = 1,
    Serial = 2,
    PciWalk = 3,
}

/// Snapshot of `[boot.kernel.cost]` counters emitted by `kernel/src/boot_cost.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct KernelBootCost {
    pub window_cycles: u64,
    pub shootdowns: u64,
    pub bucket_cycles: [u64; 4],
    pub bucket_units: [u64; 4],
}

impl KernelBootCost {
    /// Converts kernel TSC bucket cycles into proportional [`BootSpan`]s over
    /// `[base_us, base_us + window_us]` using pure `u128` integer scaling.
    pub fn to_boot_spans(&self, base_us: u64, window_us: u64, core_id: u16) -> [BootSpan; 4] {
        let denom = if self.window_cycles == 0 {
            1u128
        } else {
            self.window_cycles as u128
        };
        let phases = [
            BootPhase::Init,
            BootPhase::Init,
            BootPhase::Probe,
            BootPhase::Probe,
        ];
        let mut cursor = base_us;
        let mut out = [BootSpan {
            service_id: service_id::KERNEL,
            phase: BootPhase::Init,
            start_us: base_us,
            end_us: base_us,
            core_id,
            critical_path: true,
        }; 4];

        let mut i = 0;
        while i < 4 {
            let dur = ((self.bucket_cycles[i] as u128).saturating_mul(window_us as u128) / denom)
                as u64;
            let end = cursor.saturating_add(dur);
            out[i] = BootSpan {
                service_id: service_id::KERNEL,
                phase: phases[i],
                start_us: cursor,
                end_us: end,
                core_id,
                critical_path: true,
            };
            cursor = end;
            i += 1;
        }
        out
    }
}

/// Lifecycle phase of a service during boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BootPhase {
    Init = 0,
    Probe = 1,
    FirmwareLoad = 2,
    Ready = 3,
}

impl BootPhase {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Init),
            1 => Some(Self::Probe),
            2 => Some(Self::FirmwareLoad),
            3 => Some(Self::Ready),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Init => "Init",
            Self::Probe => "Probe",
            Self::FirmwareLoad => "FirmwareLoad",
            Self::Ready => "Ready",
        }
    }

    const fn index(self) -> usize {
        self as usize
    }
}

/// A timed boot phase span for a service on a specific CPU core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootSpan {
    pub service_id: u32,
    pub phase: BootPhase,
    pub start_us: u64,
    pub end_us: u64,
    pub core_id: u16,
    pub critical_path: bool,
}

impl BootSpan {
    /// Duration of this span in microseconds (clamped at 0 if `end_us < start_us`).
    pub const fn duration_us(&self) -> u64 {
        self.end_us.saturating_sub(self.start_us)
    }
}

/// A single IPC hop latency sample between two protection domains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IpcSample {
    pub src_pd: u32,
    pub dst_pd: u32,
    pub op_code: u16,
    pub latency_ns: u64,
    pub fast_path: bool,
}

/// A single compositor frame timing sample broken down by pipeline stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameSample {
    pub frame_seq: u64,
    pub cpu_build_us: u32,
    pub upload_us: u32,
    pub gpu_exec_us: u32,
    pub flip_wait_us: u32,
    pub direct_scanout: bool,
}

impl FrameSample {
    /// Total frame duration across all four stages in microseconds.
    pub const fn total_us(&self) -> u64 {
        (self.cpu_build_us as u64)
            + (self.upload_us as u64)
            + (self.gpu_exec_us as u64)
            + (self.flip_wait_us as u64)
    }

    /// True if this frame fits within the 360 Hz budget (`2,778 us`).
    pub const fn meets_360hz(&self) -> bool {
        self.total_us() <= TARGET_FRAME_360HZ_US
    }

    /// True if this frame fits within the 4K60 HDMI budget (`16,667 us`).
    pub const fn meets_4k60(&self) -> bool {
        self.total_us() <= TARGET_FRAME_4K60_US
    }
}

/// Unified profiler event stored in [`PerfTraceRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PerfEvent {
    Boot(BootSpan),
    Ipc(IpcSample),
    Frame(FrameSample),
}

/// Fixed-capacity (`1024` events) lock-free-style ring buffer for on-device profiling.
///
/// Overwrites the oldest slot when full and tracks sequence and drop counts via
/// atomic counters so readers can observe progress without locks or `unsafe`.
pub struct PerfTraceRing {
    slots: [Option<PerfEvent>; RING_CAPACITY],
    write_seq: AtomicU64,
    dropped: AtomicU64,
}

impl Default for PerfTraceRing {
    fn default() -> Self {
        Self::new()
    }
}

impl PerfTraceRing {
    /// Creates an empty 1024-event ring buffer.
    pub const fn new() -> Self {
        Self {
            slots: [None; RING_CAPACITY],
            write_seq: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
        }
    }

    /// Returns the fixed capacity (`1024`).
    pub const fn capacity(&self) -> usize {
        RING_CAPACITY
    }

    /// Returns the total number of events recorded since creation or `clear()`.
    pub fn total_recorded(&self) -> u64 {
        self.write_seq.load(Ordering::Acquire)
    }

    /// Returns the number of oldest events overwritten due to ring wraparound.
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Acquire)
    }

    /// Returns the number of live events currently retained in the ring (`0..=1024`).
    pub fn len(&self) -> usize {
        let seq = self.total_recorded();
        if seq >= RING_CAPACITY as u64 {
            RING_CAPACITY
        } else {
            seq as usize
        }
    }

    /// Returns `true` if no events have been recorded.
    pub fn is_empty(&self) -> bool {
        self.total_recorded() == 0
    }

    /// Resets the ring buffer to empty.
    pub fn clear(&mut self) {
        for slot in self.slots.iter_mut() {
            *slot = None;
        }
        self.write_seq.store(0, Ordering::Release);
        self.dropped.store(0, Ordering::Release);
    }

    /// Pushes an event into the ring, overwriting the oldest entry if full.
    pub fn push(&mut self, event: PerfEvent) {
        let seq = self.write_seq.load(Ordering::Relaxed);
        let idx = (seq % RING_CAPACITY as u64) as usize;
        if seq >= RING_CAPACITY as u64 {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
        self.slots[idx] = Some(event);
        self.write_seq.store(seq.wrapping_add(1), Ordering::Release);
    }

    /// Convenience wrapper to push a [`BootSpan`].
    pub fn push_boot(&mut self, span: BootSpan) {
        self.push(PerfEvent::Boot(span));
    }

    /// Convenience wrapper to push an [`IpcSample`].
    pub fn push_ipc(&mut self, sample: IpcSample) {
        self.push(PerfEvent::Ipc(sample));
    }

    /// Convenience wrapper to push a [`FrameSample`].
    pub fn push_frame(&mut self, sample: FrameSample) {
        self.push(PerfEvent::Frame(sample));
    }

    /// Returns all retained events in chronological insertion order (oldest to newest).
    pub fn ordered_events(&self) -> Vec<PerfEvent> {
        let total = self.total_recorded();
        let count = self.len();
        let mut out = Vec::with_capacity(count);
        if count == 0 {
            return out;
        }
        let start_seq = total.saturating_sub(count as u64);
        let mut i = 0u64;
        while i < count as u64 {
            let idx = ((start_seq + i) % RING_CAPACITY as u64) as usize;
            if let Some(ev) = self.slots[idx] {
                out.push(ev);
            }
            i += 1;
        }
        out
    }

    /// Extracts all retained [`BootSpan`]s in chronological order.
    pub fn boot_spans(&self) -> Vec<BootSpan> {
        let mut out = Vec::new();
        for ev in self.ordered_events() {
            if let PerfEvent::Boot(s) = ev {
                out.push(s);
            }
        }
        out
    }

    /// Extracts all retained [`IpcSample`]s in chronological order.
    pub fn ipc_samples(&self) -> Vec<IpcSample> {
        let mut out = Vec::new();
        for ev in self.ordered_events() {
            if let PerfEvent::Ipc(s) = ev {
                out.push(s);
            }
        }
        out
    }

    /// Extracts all retained [`FrameSample`]s in chronological order.
    pub fn frame_samples(&self) -> Vec<FrameSample> {
        let mut out = Vec::new();
        for ev in self.ordered_events() {
            if let PerfEvent::Frame(s) = ev {
                out.push(s);
            }
        }
        out
    }

    /// Computes IPC latency percentiles and fast-path compliance summary.
    pub fn ipc_summary(&self) -> Option<IpcSummary> {
        let samples = self.ipc_samples();
        summarize_ipc(&samples)
    }

    /// Computes compositor frame-budget breakdown vs 360 Hz and 4K60 targets.
    pub fn frame_summary(&self) -> Option<FrameSummary> {
        let samples = self.frame_samples();
        summarize_frames(&samples)
    }

    /// Runs the boot critical-path waterfall analyzer on retained boot spans.
    pub fn analyze_boot(&self, top_n: usize) -> BootWaterfallReport {
        let spans = self.boot_spans();
        analyze_boot_waterfall(&spans, top_n)
    }

    /// Serializes the ring buffer into the compact `SXPT` v1 binary wire format
    /// sealed with an IEEE 802.3 CRC32 checksum.
    pub fn export_sxpt(&self) -> Vec<u8> {
        let events = self.ordered_events();
        let mut buf = Vec::with_capacity(
            SXPT_HEADER_LEN + events.len() * 26 + SXPT_TRAILER_LEN,
        );

        // Header (24 bytes)
        buf.extend_from_slice(&SXPT_MAGIC);
        buf.extend_from_slice(&SXPT_VERSION.to_le_bytes());
        buf.extend_from_slice(&SXPT_FLAG_CRC32.to_le_bytes());
        buf.extend_from_slice(&(events.len() as u32).to_le_bytes());
        buf.extend_from_slice(&self.dropped().to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());

        // Event records
        for ev in events {
            match ev {
                PerfEvent::Boot(s) => {
                    buf.push(1u8);
                    buf.extend_from_slice(&s.service_id.to_le_bytes());
                    buf.push(s.phase as u8);
                    buf.push(if s.critical_path { 1 } else { 0 });
                    buf.extend_from_slice(&s.core_id.to_le_bytes());
                    buf.extend_from_slice(&s.start_us.to_le_bytes());
                    buf.extend_from_slice(&s.end_us.to_le_bytes());
                }
                PerfEvent::Ipc(s) => {
                    buf.push(2u8);
                    buf.extend_from_slice(&s.src_pd.to_le_bytes());
                    buf.extend_from_slice(&s.dst_pd.to_le_bytes());
                    buf.extend_from_slice(&s.op_code.to_le_bytes());
                    buf.push(if s.fast_path { 1 } else { 0 });
                    buf.extend_from_slice(&s.latency_ns.to_le_bytes());
                }
                PerfEvent::Frame(s) => {
                    buf.push(3u8);
                    buf.extend_from_slice(&s.frame_seq.to_le_bytes());
                    buf.extend_from_slice(&s.cpu_build_us.to_le_bytes());
                    buf.extend_from_slice(&s.upload_us.to_le_bytes());
                    buf.extend_from_slice(&s.gpu_exec_us.to_le_bytes());
                    buf.extend_from_slice(&s.flip_wait_us.to_le_bytes());
                    buf.push(if s.direct_scanout { 1 } else { 0 });
                }
            }
        }

        // Trailer: IEEE 802.3 CRC32 over header + records
        let crc = crc32_ieee(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        buf
    }

    /// Decodes and verifies an `SXPT` v1 binary trace back into a [`PerfTraceRing`].
    pub fn import_sxpt(data: &[u8]) -> Result<Self, SxptError> {
        if data.len() < SXPT_HEADER_LEN + SXPT_TRAILER_LEN {
            return Err(SxptError::Truncated);
        }
        if data[0..4] != SXPT_MAGIC {
            return Err(SxptError::BadMagic);
        }
        let version = read_u16_le(data, 4)?;
        if version != SXPT_VERSION {
            return Err(SxptError::UnsupportedVersion(version));
        }
        let flags = read_u16_le(data, 6)?;
        if (flags & SXPT_FLAG_CRC32) != 0 {
            let body_end = data.len() - SXPT_TRAILER_LEN;
            let expected_crc = read_u32_le(data, body_end)?;
            let actual_crc = crc32_ieee(&data[..body_end]);
            if expected_crc != actual_crc {
                return Err(SxptError::CrcMismatch {
                    expected: expected_crc,
                    actual: actual_crc,
                });
            }
        }

        let event_count = read_u32_le(data, 8)? as usize;
        let dropped_count = read_u64_le(data, 12)?;
        let body_end = data.len() - SXPT_TRAILER_LEN;
        let mut cursor = SXPT_HEADER_LEN;

        let mut ring = PerfTraceRing::new();
        for _ in 0..event_count {
            if cursor >= body_end {
                return Err(SxptError::Truncated);
            }
            let tag = data[cursor];
            cursor += 1;
            match tag {
                1 => {
                    if cursor + 24 > body_end {
                        return Err(SxptError::Truncated);
                    }
                    let service_id = read_u32_le(data, cursor)?;
                    let phase_raw = data[cursor + 4];
                    let phase = BootPhase::from_u8(phase_raw)
                        .ok_or(SxptError::InvalidBootPhase(phase_raw))?;
                    let critical_path = data[cursor + 5] != 0;
                    let core_id = read_u16_le(data, cursor + 6)?;
                    let start_us = read_u64_le(data, cursor + 8)?;
                    let end_us = read_u64_le(data, cursor + 16)?;
                    cursor += 24;
                    ring.push_boot(BootSpan {
                        service_id,
                        phase,
                        start_us,
                        end_us,
                        core_id,
                        critical_path,
                    });
                }
                2 => {
                    if cursor + 19 > body_end {
                        return Err(SxptError::Truncated);
                    }
                    let src_pd = read_u32_le(data, cursor)?;
                    let dst_pd = read_u32_le(data, cursor + 4)?;
                    let op_code = read_u16_le(data, cursor + 8)?;
                    let fast_path = data[cursor + 10] != 0;
                    let latency_ns = read_u64_le(data, cursor + 11)?;
                    cursor += 19;
                    ring.push_ipc(IpcSample {
                        src_pd,
                        dst_pd,
                        op_code,
                        latency_ns,
                        fast_path,
                    });
                }
                3 => {
                    if cursor + 25 > body_end {
                        return Err(SxptError::Truncated);
                    }
                    let frame_seq = read_u64_le(data, cursor)?;
                    let cpu_build_us = read_u32_le(data, cursor + 8)?;
                    let upload_us = read_u32_le(data, cursor + 12)?;
                    let gpu_exec_us = read_u32_le(data, cursor + 16)?;
                    let flip_wait_us = read_u32_le(data, cursor + 20)?;
                    let direct_scanout = data[cursor + 24] != 0;
                    cursor += 25;
                    ring.push_frame(FrameSample {
                        frame_seq,
                        cpu_build_us,
                        upload_us,
                        gpu_exec_us,
                        flip_wait_us,
                        direct_scanout,
                    });
                }
                other => return Err(SxptError::InvalidEventTag(other)),
            }
        }

        if cursor != body_end {
            return Err(SxptError::TrailingBytes);
        }

        // Preserve original dropped count recorded at export time.
        ring.dropped.store(dropped_count, Ordering::Release);
        Ok(ring)
    }
}

/// Errors returned when decoding an `SXPT` v1 binary trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SxptError {
    Truncated,
    BadMagic,
    UnsupportedVersion(u16),
    CrcMismatch { expected: u32, actual: u32 },
    InvalidEventTag(u8),
    InvalidBootPhase(u8),
    TrailingBytes,
}

/// Exact integer summary statistics (`+soft-float` safe).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PercentileStats {
    pub count: u64,
    pub min: u64,
    pub p50: u64,
    pub p95: u64,
    pub p99: u64,
    pub max: u64,
    pub mean: u64,
}

/// Computes exact integer nearest-rank percentiles (`p50`, `p95`, `p99`),
/// `min`, `max`, and truncated integer `mean` without any floating-point math.
///
/// Nearest-rank index for percentile `p` in `1..=100` over `n` sorted samples:
/// `rank = ceil(p * n / 100) = (p * n + 99) / 100`, `idx = rank - 1`.
pub fn compute_percentiles(samples: &[u64]) -> Option<PercentileStats> {
    if samples.is_empty() {
        return None;
    }
    let mut sorted = Vec::with_capacity(samples.len());
    let mut sum: u128 = 0;
    for &v in samples {
        sorted.push(v);
        sum = sum.saturating_add(v as u128);
    }
    sorted.sort_unstable();

    let n = sorted.len();
    let pick = |p: usize| -> u64 {
        let rank = (p.saturating_mul(n).saturating_add(99)) / 100;
        let idx = rank.saturating_sub(1).min(n - 1);
        sorted[idx]
    };

    Some(PercentileStats {
        count: n as u64,
        min: sorted[0],
        p50: pick(50),
        p95: pick(95),
        p99: pick(99),
        max: sorted[n - 1],
        mean: (sum / (n as u128)) as u64,
    })
}

/// Summary of IPC latency samples against the 200-400 ns target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct IpcSummary {
    pub latency_ns: PercentileStats,
    pub fast_path_count: u64,
    pub slow_path_count: u64,
    pub within_target_400ns_count: u64,
}

/// Summarizes a slice of [`IpcSample`]s.
pub fn summarize_ipc(samples: &[IpcSample]) -> Option<IpcSummary> {
    if samples.is_empty() {
        return None;
    }
    let mut latencies = Vec::with_capacity(samples.len());
    let mut fast_path_count = 0u64;
    let mut slow_path_count = 0u64;
    let mut within_target_400ns_count = 0u64;

    for s in samples {
        latencies.push(s.latency_ns);
        if s.fast_path {
            fast_path_count += 1;
        } else {
            slow_path_count += 1;
        }
        if s.latency_ns <= TARGET_IPC_NS_MAX {
            within_target_400ns_count += 1;
        }
    }

    let latency_ns = compute_percentiles(&latencies)?;
    Some(IpcSummary {
        latency_ns,
        fast_path_count,
        slow_path_count,
        within_target_400ns_count,
    })
}

/// Summary of compositor frame samples against 360 Hz (`2,778 us`) and 4K60 (`16,667 us`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct FrameSummary {
    pub total_us: PercentileStats,
    pub cpu_build_mean_us: u64,
    pub upload_mean_us: u64,
    pub gpu_exec_mean_us: u64,
    pub flip_wait_mean_us: u64,
    pub direct_scanout_count: u64,
    pub within_360hz_count: u64,
    pub within_4k60_count: u64,
}

/// Summarizes a slice of [`FrameSample`]s.
pub fn summarize_frames(samples: &[FrameSample]) -> Option<FrameSummary> {
    if samples.is_empty() {
        return None;
    }
    let mut totals = Vec::with_capacity(samples.len());
    let mut cpu_sum = 0u128;
    let mut upload_sum = 0u128;
    let mut gpu_sum = 0u128;
    let mut flip_sum = 0u128;
    let mut direct_scanout_count = 0u64;
    let mut within_360hz_count = 0u64;
    let mut within_4k60_count = 0u64;

    for s in samples {
        totals.push(s.total_us());
        cpu_sum += s.cpu_build_us as u128;
        upload_sum += s.upload_us as u128;
        gpu_sum += s.gpu_exec_us as u128;
        flip_sum += s.flip_wait_us as u128;
        if s.direct_scanout {
            direct_scanout_count += 1;
        }
        if s.meets_360hz() {
            within_360hz_count += 1;
        }
        if s.meets_4k60() {
            within_4k60_count += 1;
        }
    }

    let n = samples.len() as u128;
    let total_us = compute_percentiles(&totals)?;
    Some(FrameSummary {
        total_us,
        cpu_build_mean_us: (cpu_sum / n) as u64,
        upload_mean_us: (upload_sum / n) as u64,
        gpu_exec_mean_us: (gpu_sum / n) as u64,
        flip_wait_mean_us: (flip_sum / n) as u64,
        direct_scanout_count,
        within_360hz_count,
        within_4k60_count,
    })
}

/// Aggregated boot cost for a single service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServiceBootCost {
    pub service_id: u32,
    pub total_us: u64,
    pub critical_us: u64,
    pub earliest_start_us: u64,
    pub latest_end_us: u64,
    pub span_count: u32,
    pub on_critical_path: bool,
    /// Per-phase microseconds indexed by `BootPhase as usize`:
    /// `[Init, Probe, FirmwareLoad, Ready]`.
    pub phase_us: [u64; 4],
}

impl ServiceBootCost {
    /// Wall-clock duration from earliest start to latest end for this service.
    pub const fn wall_us(&self) -> u64 {
        self.latest_end_us.saturating_sub(self.earliest_start_us)
    }
}

/// Output of [`analyze_boot_waterfall`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootWaterfallReport {
    pub boot_start_us: u64,
    pub first_desktop_pixels_us: u64,
    pub total_boot_us: u64,
    pub total_span_work_us: u64,
    pub critical_path_work_us: u64,
    /// Merged wall-clock union of all critical-path spans.
    pub critical_path_union_us: u64,
    /// Non-critical CPU work that ran before `first_desktop_pixels_us` (deferrable).
    pub non_critical_before_desktop_us: u64,
    /// Wall-clock savings achievable by parallelizing sequential critical-path
    /// services down to the single longest critical-path service.
    pub potential_parallel_savings_us: u64,
    /// Estimated contention savings from deferring non-critical spans that ran
    /// before desktop pixels on the same cores as critical-path work.
    pub potential_deferral_savings_us: u64,
    /// Combined estimated savings (capped so projected boot >= longest critical service).
    pub potential_total_savings_us: u64,
    /// True if `total_boot_us <= TARGET_BOOT_US` (`1,500,000 us`).
    pub meets_target_1500ms: bool,
    /// Top-N slowest services on the critical path, sorted descending by `critical_us`.
    pub top_bottlenecks: Vec<ServiceBootCost>,
    /// Non-critical services that ran before `first_desktop_pixels_us`, sorted descending by `total_us`.
    pub deferrable_services: Vec<ServiceBootCost>,
}

/// Analyzes boot spans to identify the top-N slowest services on the critical path
/// to first desktop pixels and estimates time saved by parallelizing critical-path
/// services and deferring non-critical pre-desktop work.
pub fn analyze_boot_waterfall(spans: &[BootSpan], top_n: usize) -> BootWaterfallReport {
    if spans.is_empty() {
        return BootWaterfallReport {
            boot_start_us: 0,
            first_desktop_pixels_us: 0,
            total_boot_us: 0,
            total_span_work_us: 0,
            critical_path_work_us: 0,
            critical_path_union_us: 0,
            non_critical_before_desktop_us: 0,
            potential_parallel_savings_us: 0,
            potential_deferral_savings_us: 0,
            potential_total_savings_us: 0,
            meets_target_1500ms: true,
            top_bottlenecks: Vec::new(),
            deferrable_services: Vec::new(),
        };
    }

    let mut boot_start_us = u64::MAX;
    let mut max_all_end_us = 0u64;
    let mut max_crit_end_us = 0u64;
    let mut has_crit = false;
    let mut total_span_work_us = 0u64;
    let mut critical_path_work_us = 0u64;

    let mut crit_intervals: Vec<(u64, u64)> = Vec::new();
    let mut crit_cores: Vec<u16> = Vec::new();
    let mut services: Vec<ServiceBootCost> = Vec::new();

    for s in spans {
        let dur = s.duration_us();
        if s.start_us < boot_start_us {
            boot_start_us = s.start_us;
        }
        if s.end_us > max_all_end_us {
            max_all_end_us = s.end_us;
        }
        total_span_work_us = total_span_work_us.saturating_add(dur);

        if s.critical_path {
            has_crit = true;
            if s.end_us > max_crit_end_us {
                max_crit_end_us = s.end_us;
            }
            critical_path_work_us = critical_path_work_us.saturating_add(dur);
            if s.end_us > s.start_us {
                crit_intervals.push((s.start_us, s.end_us));
            }
            if !crit_cores.contains(&s.core_id) {
                crit_cores.push(s.core_id);
            }
        }

        if let Some(entry) = services.iter_mut().find(|e| e.service_id == s.service_id) {
            entry.total_us = entry.total_us.saturating_add(dur);
            if s.critical_path {
                entry.critical_us = entry.critical_us.saturating_add(dur);
                entry.on_critical_path = true;
            }
            if s.start_us < entry.earliest_start_us {
                entry.earliest_start_us = s.start_us;
            }
            if s.end_us > entry.latest_end_us {
                entry.latest_end_us = s.end_us;
            }
            entry.span_count = entry.span_count.saturating_add(1);
            entry.phase_us[s.phase.index()] =
                entry.phase_us[s.phase.index()].saturating_add(dur);
        } else {
            let mut phase_us = [0u64; 4];
            phase_us[s.phase.index()] = dur;
            services.push(ServiceBootCost {
                service_id: s.service_id,
                total_us: dur,
                critical_us: if s.critical_path { dur } else { 0 },
                earliest_start_us: s.start_us,
                latest_end_us: s.end_us,
                span_count: 1,
                on_critical_path: s.critical_path,
                phase_us,
            });
        }
    }

    let first_desktop_pixels_us = if has_crit {
        max_crit_end_us
    } else {
        max_all_end_us
    };
    let total_boot_us = first_desktop_pixels_us.saturating_sub(boot_start_us);
    let critical_path_union_us = merged_interval_union_us(&mut crit_intervals);

    // Compute non-critical work occurring before first desktop pixels.
    let mut non_critical_before_desktop_us = 0u64;
    let mut same_core_non_crit_intervals: Vec<(u64, u64)> = Vec::new();
    for s in spans {
        if !s.critical_path && s.start_us < first_desktop_pixels_us {
            let clipped_end = s.end_us.min(first_desktop_pixels_us);
            let clipped_dur = clipped_end.saturating_sub(s.start_us);
            non_critical_before_desktop_us =
                non_critical_before_desktop_us.saturating_add(clipped_dur);
            if clipped_dur > 0 && crit_cores.contains(&s.core_id) {
                same_core_non_crit_intervals.push((s.start_us, clipped_end));
            }
        }
    }
    let potential_deferral_savings_us =
        merged_interval_union_us(&mut same_core_non_crit_intervals);

    // Longest single critical-path service defines the lower bound under full
    // cross-service parallelization.
    let mut longest_critical_service_us = 0u64;
    let mut top_bottlenecks: Vec<ServiceBootCost> = Vec::new();
    let mut deferrable_services: Vec<ServiceBootCost> = Vec::new();

    for svc in services {
        if svc.on_critical_path {
            if svc.critical_us > longest_critical_service_us {
                longest_critical_service_us = svc.critical_us;
            }
            top_bottlenecks.push(svc);
        } else if svc.earliest_start_us < first_desktop_pixels_us {
            deferrable_services.push(svc);
        }
    }

    top_bottlenecks.sort_unstable_by(|a, b| {
        b.critical_us
            .cmp(&a.critical_us)
            .then_with(|| b.total_us.cmp(&a.total_us))
            .then_with(|| a.service_id.cmp(&b.service_id))
    });
    if top_bottlenecks.len() > top_n {
        top_bottlenecks.truncate(top_n);
    }

    deferrable_services.sort_unstable_by(|a, b| {
        b.total_us
            .cmp(&a.total_us)
            .then_with(|| a.service_id.cmp(&b.service_id))
    });

    let potential_parallel_savings_us =
        critical_path_union_us.saturating_sub(longest_critical_service_us);
    let max_possible_savings = total_boot_us.saturating_sub(longest_critical_service_us);
    let potential_total_savings_us = potential_parallel_savings_us
        .saturating_add(potential_deferral_savings_us)
        .min(max_possible_savings);

    BootWaterfallReport {
        boot_start_us,
        first_desktop_pixels_us,
        total_boot_us,
        total_span_work_us,
        critical_path_work_us,
        critical_path_union_us,
        non_critical_before_desktop_us,
        potential_parallel_savings_us,
        potential_deferral_savings_us,
        potential_total_savings_us,
        meets_target_1500ms: total_boot_us <= TARGET_BOOT_US,
        top_bottlenecks,
        deferrable_services,
    }
}

/// Computes the total length of the union of `[start, end)` intervals.
fn merged_interval_union_us(intervals: &mut [(u64, u64)]) -> u64 {
    if intervals.is_empty() {
        return 0;
    }
    intervals.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut total = 0u64;
    let mut cur_start = intervals[0].0;
    let mut cur_end = intervals[0].1;
    let mut i = 1;
    while i < intervals.len() {
        let (s, e) = intervals[i];
        if s <= cur_end {
            if e > cur_end {
                cur_end = e;
            }
        } else {
            total = total.saturating_add(cur_end.saturating_sub(cur_start));
            cur_start = s;
            cur_end = e;
        }
        i += 1;
    }
    total.saturating_add(cur_end.saturating_sub(cur_start))
}

/// Computes standard IEEE 802.3 CRC32 (polynomial `0xEDB88320`, matches Python `zlib.crc32`).
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        crc ^= b as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
    }
    !crc
}

fn read_u16_le(data: &[u8], offset: usize) -> Result<u16, SxptError> {
    if offset + 2 > data.len() {
        return Err(SxptError::Truncated);
    }
    Ok(u16::from_le_bytes([data[offset], data[offset + 1]]))
}

fn read_u32_le(data: &[u8], offset: usize) -> Result<u32, SxptError> {
    if offset + 4 > data.len() {
        return Err(SxptError::Truncated);
    }
    Ok(u32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ]))
}

fn read_u64_le(data: &[u8], offset: usize) -> Result<u64, SxptError> {
    if offset + 8 > data.len() {
        return Err(SxptError::Truncated);
    }
    Ok(u64::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
        data[offset + 4],
        data[offset + 5],
        data[offset + 6],
        data[offset + 7],
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn test_ring_basic_push_and_order() {
        let mut ring = PerfTraceRing::new();
        assert!(ring.is_empty());
        assert_eq!(ring.capacity(), 1024);

        ring.push_boot(BootSpan {
            service_id: service_id::KERNEL,
            phase: BootPhase::Init,
            start_us: 0,
            end_us: 120_000,
            core_id: 0,
            critical_path: true,
        });
        ring.push_ipc(IpcSample {
            src_pd: 1,
            dst_pd: 9,
            op_code: 102,
            latency_ns: 310,
            fast_path: true,
        });
        ring.push_frame(FrameSample {
            frame_seq: 1,
            cpu_build_us: 600,
            upload_us: 200,
            gpu_exec_us: 1_100,
            flip_wait_us: 300,
            direct_scanout: true,
        });

        assert_eq!(ring.len(), 3);
        assert_eq!(ring.total_recorded(), 3);
        assert_eq!(ring.dropped(), 0);
        let events = ring.ordered_events();
        assert_eq!(events.len(), 3);
        assert!(matches!(events[0], PerfEvent::Boot(_)));
        assert!(matches!(events[1], PerfEvent::Ipc(_)));
        assert!(matches!(events[2], PerfEvent::Frame(_)));
    }

    #[test]
    fn test_ring_wraparound_overwrites_oldest_and_counts_drops() {
        let mut ring = PerfTraceRing::new();
        for i in 0u64..1500 {
            ring.push_frame(FrameSample {
                frame_seq: i,
                cpu_build_us: 500,
                upload_us: 100,
                gpu_exec_us: 800,
                flip_wait_us: 200,
                direct_scanout: true,
            });
        }

        assert_eq!(ring.len(), RING_CAPACITY);
        assert_eq!(ring.total_recorded(), 1500);
        assert_eq!(ring.dropped(), 1500 - RING_CAPACITY as u64);

        let frames = ring.frame_samples();
        assert_eq!(frames.len(), RING_CAPACITY);
        assert_eq!(frames[0].frame_seq, 476);
        assert_eq!(frames[RING_CAPACITY - 1].frame_seq, 1499);
    }

    #[test]
    fn test_ring_clear_resets_state() {
        let mut ring = PerfTraceRing::new();
        ring.push_ipc(IpcSample {
            src_pd: 2,
            dst_pd: 3,
            op_code: 7,
            latency_ns: 250,
            fast_path: true,
        });
        assert_eq!(ring.len(), 1);
        ring.clear();
        assert!(ring.is_empty());
        assert_eq!(ring.total_recorded(), 0);
        assert_eq!(ring.dropped(), 0);
        assert!(ring.ordered_events().is_empty());
    }

    #[test]
    fn test_percentiles_exact_100_samples() {
        let mut samples = Vec::new();
        for i in (1u64..=100).rev() {
            samples.push(i * 10);
        }
        let stats = compute_percentiles(&samples).expect("non-empty");
        assert_eq!(stats.count, 100);
        assert_eq!(stats.min, 10);
        assert_eq!(stats.p50, 500);
        assert_eq!(stats.p95, 950);
        assert_eq!(stats.p99, 990);
        assert_eq!(stats.max, 1000);
        assert_eq!(stats.mean, 505);
    }

    #[test]
    fn test_percentiles_edge_cases_and_no_overflow() {
        assert_eq!(compute_percentiles(&[]), None);

        let single = compute_percentiles(&[42]).expect("single");
        assert_eq!(single.min, 42);
        assert_eq!(single.p50, 42);
        assert_eq!(single.p95, 42);
        assert_eq!(single.p99, 42);
        assert_eq!(single.max, 42);
        assert_eq!(single.mean, 42);

        let big = u64::MAX - 10;
        let large_stats = compute_percentiles(&[big, big, big]).expect("large");
        assert_eq!(large_stats.mean, big);
        assert_eq!(large_stats.p99, big);
    }

    #[test]
    fn test_boot_waterfall_empty() {
        let report = analyze_boot_waterfall(&[], 5);
        assert_eq!(report.total_boot_us, 0);
        assert!(report.meets_target_1500ms);
        assert!(report.top_bottlenecks.is_empty());
        assert!(report.deferrable_services.is_empty());
    }

    #[test]
    fn test_boot_waterfall_top_n_bottlenecks_and_phases() {
        let spans = [
            BootSpan {
                service_id: service_id::KERNEL,
                phase: BootPhase::Init,
                start_us: 0,
                end_us: 400_000,
                core_id: 0,
                critical_path: true,
            },
            BootSpan {
                service_id: service_id::SEXDISPLAY,
                phase: BootPhase::Probe,
                start_us: 400_000,
                end_us: 900_000,
                core_id: 0,
                critical_path: true,
            },
            BootSpan {
                service_id: service_id::SEXDISPLAY,
                phase: BootPhase::FirmwareLoad,
                start_us: 900_000,
                end_us: 2_100_000,
                core_id: 0,
                critical_path: true,
            },
            BootSpan {
                service_id: service_id::LINEN_DESKTOP,
                phase: BootPhase::Ready,
                start_us: 2_100_000,
                end_us: 2_600_000,
                core_id: 1,
                critical_path: true,
            },
        ];

        let report = analyze_boot_waterfall(&spans, 2);
        assert_eq!(report.total_boot_us, 2_600_000);
        assert!(!report.meets_target_1500ms);
        assert_eq!(report.top_bottlenecks.len(), 2);
        // Slowest is sexdisplay (500ms Probe + 1200ms FirmwareLoad = 1700ms)
        assert_eq!(report.top_bottlenecks[0].service_id, service_id::SEXDISPLAY);
        assert_eq!(report.top_bottlenecks[0].critical_us, 1_700_000);
        assert_eq!(report.top_bottlenecks[0].phase_us[BootPhase::Probe as usize], 500_000);
        assert_eq!(
            report.top_bottlenecks[0].phase_us[BootPhase::FirmwareLoad as usize],
            1_200_000
        );
        // Second slowest is linen-desktop (500ms)
        assert_eq!(report.top_bottlenecks[1].service_id, service_id::LINEN_DESKTOP);
        assert_eq!(report.top_bottlenecks[1].critical_us, 500_000);
        // Parallelizing critical services down to 1,700ms saves 900ms
        assert_eq!(report.potential_parallel_savings_us, 900_000);
    }

    #[test]
    fn test_boot_waterfall_overlapping_critical_and_deferrable_savings() {
        let spans = [
            BootSpan {
                service_id: service_id::KERNEL,
                phase: BootPhase::Init,
                start_us: 0,
                end_us: 500_000,
                core_id: 0,
                critical_path: true,
            },
            BootSpan {
                service_id: service_id::SEXDISPLAY,
                phase: BootPhase::Init,
                start_us: 300_000,
                end_us: 1_100_000,
                core_id: 1,
                critical_path: true,
            },
            // Non-critical USB probe running on core 0 before desktop pixels
            BootSpan {
                service_id: service_id::SEXUSB,
                phase: BootPhase::Probe,
                start_us: 500_000,
                end_us: 900_000,
                core_id: 0,
                critical_path: false,
            },
            // Non-critical files service finishing after desktop pixels (clipped)
            BootSpan {
                service_id: service_id::SEXFILES,
                phase: BootPhase::Ready,
                start_us: 1_000_000,
                end_us: 1_500_000,
                core_id: 2,
                critical_path: false,
            },
        ];

        let report = analyze_boot_waterfall(&spans, 5);
        assert_eq!(report.first_desktop_pixels_us, 1_100_000);
        assert_eq!(report.total_boot_us, 1_100_000);
        assert!(report.meets_target_1500ms);
        // Union of [0, 500k] and [300k, 1100k] is 1,100,000
        assert_eq!(report.critical_path_union_us, 1_100_000);
        // Non-critical before desktop: 400k (USB) + 100k clipped (Files) = 500k
        assert_eq!(report.non_critical_before_desktop_us, 500_000);
        // Same-core deferral savings: USB ran on core 0 (which is a critical core)
        assert_eq!(report.potential_deferral_savings_us, 400_000);
        assert_eq!(report.deferrable_services.len(), 2);
        assert_eq!(report.deferrable_services[0].service_id, service_id::SEXFILES);
        assert_eq!(report.deferrable_services[1].service_id, service_id::SEXUSB);
    }

    #[test]
    fn test_ipc_summary_fast_path_and_target() {
        let mut ring = PerfTraceRing::new();
        ring.push_ipc(IpcSample {
            src_pd: 10,
            dst_pd: 9,
            op_code: 102,
            latency_ns: 220,
            fast_path: true,
        });
        ring.push_ipc(IpcSample {
            src_pd: 10,
            dst_pd: 9,
            op_code: 102,
            latency_ns: 380,
            fast_path: true,
        });
        ring.push_ipc(IpcSample {
            src_pd: 10,
            dst_pd: 9,
            op_code: 102,
            latency_ns: 2_066,
            fast_path: false,
        });

        let summary = ring.ipc_summary().expect("ipc summary");
        assert_eq!(summary.latency_ns.count, 3);
        assert_eq!(summary.latency_ns.p50, 380);
        assert_eq!(summary.latency_ns.max, 2_066);
        assert_eq!(summary.fast_path_count, 2);
        assert_eq!(summary.slow_path_count, 1);
        assert_eq!(summary.within_target_400ns_count, 2);
    }

    #[test]
    fn test_frame_summary_360hz_and_4k60_budgets() {
        let mut ring = PerfTraceRing::new();
        // Frame 1: 2,200 us -> passes 360 Hz & 4K60, direct scanout
        ring.push_frame(FrameSample {
            frame_seq: 1,
            cpu_build_us: 600,
            upload_us: 200,
            gpu_exec_us: 1_100,
            flip_wait_us: 300,
            direct_scanout: true,
        });
        // Frame 2: 7,000 us (x17 baseline) -> misses 360 Hz, passes 4K60
        ring.push_frame(FrameSample {
            frame_seq: 2,
            cpu_build_us: 2_000,
            upload_us: 1_000,
            gpu_exec_us: 3_000,
            flip_wait_us: 1_000,
            direct_scanout: false,
        });
        // Frame 3: 18,000 us -> misses both 360 Hz & 4K60
        ring.push_frame(FrameSample {
            frame_seq: 3,
            cpu_build_us: 4_000,
            upload_us: 2_000,
            gpu_exec_us: 9_000,
            flip_wait_us: 3_000,
            direct_scanout: false,
        });

        let summary = ring.frame_summary().expect("frame summary");
        assert_eq!(summary.total_us.count, 3);
        assert_eq!(summary.total_us.p50, 7_000);
        assert_eq!(summary.total_us.max, 18_000);
        assert_eq!(summary.direct_scanout_count, 1);
        assert_eq!(summary.within_360hz_count, 1);
        assert_eq!(summary.within_4k60_count, 2);
        assert_eq!(summary.cpu_build_mean_us, 2_200);
        assert_eq!(summary.upload_mean_us, 1_066);
        assert_eq!(summary.gpu_exec_mean_us, 4_366);
        assert_eq!(summary.flip_wait_mean_us, 1_433);
    }

    #[test]
    fn test_kernel_boot_cost_to_spans_scaling() {
        let cost = KernelBootCost {
            window_cycles: 1_000_000,
            shootdowns: 12,
            bucket_cycles: [250_000, 150_000, 100_000, 500_000],
            bucket_units: [16, 4096, 800, 64],
        };
        let spans = cost.to_boot_spans(10_000, 200_000, 0);
        assert_eq!(spans[0].duration_us(), 50_000);
        assert_eq!(spans[1].duration_us(), 30_000);
        assert_eq!(spans[2].duration_us(), 20_000);
        assert_eq!(spans[3].duration_us(), 100_000);
        assert_eq!(spans[3].end_us, 210_000);
        assert_eq!(spans[3].phase, BootPhase::Probe);
    }

    #[test]
    fn test_crc32_ieee_standard_vector() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn test_sxpt_v1_round_trip_preserves_events_and_drops() {
        let mut ring = PerfTraceRing::new();
        for i in 0u64..1030 {
            ring.push_ipc(IpcSample {
                src_pd: 1,
                dst_pd: 2,
                op_code: (i % 16) as u16,
                latency_ns: 200 + (i % 500),
                fast_path: i % 2 == 0,
            });
        }
        ring.push_boot(BootSpan {
            service_id: service_id::SEXDISPLAY,
            phase: BootPhase::FirmwareLoad,
            start_us: 100_000,
            end_us: 450_000,
            core_id: 3,
            critical_path: true,
        });
        ring.push_frame(FrameSample {
            frame_seq: 99,
            cpu_build_us: 410,
            upload_us: 120,
            gpu_exec_us: 900,
            flip_wait_us: 150,
            direct_scanout: true,
        });

        let blob = ring.export_sxpt();
        assert_eq!(&blob[0..4], b"SXPT");

        let decoded = PerfTraceRing::import_sxpt(&blob).expect("valid SXPT");
        assert_eq!(decoded.len(), ring.len());
        assert_eq!(decoded.dropped(), ring.dropped());
        assert_eq!(decoded.ordered_events(), ring.ordered_events());
    }

    #[test]
    fn test_sxpt_v1_rejects_corrupted_crc_and_bad_headers() {
        let mut ring = PerfTraceRing::new();
        ring.push_boot(BootSpan {
            service_id: service_id::KERNEL,
            phase: BootPhase::Init,
            start_us: 0,
            end_us: 50_000,
            core_id: 0,
            critical_path: true,
        });

        let blob = ring.export_sxpt();

        // Corrupt a payload byte -> CRC mismatch
        let mut bad_crc = blob.clone();
        bad_crc[SXPT_HEADER_LEN + 2] ^= 0xFF;
        assert!(matches!(
            PerfTraceRing::import_sxpt(&bad_crc),
            Err(SxptError::CrcMismatch { .. })
        ));

        // Corrupt magic
        let mut bad_magic = blob.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            PerfTraceRing::import_sxpt(&bad_magic).err(),
            Some(SxptError::BadMagic)
        );

        // Unsupported version
        let mut bad_ver = blob.clone();
        bad_ver[4] = 2;
        bad_ver[5] = 0;
        assert_eq!(
            PerfTraceRing::import_sxpt(&bad_ver).err(),
            Some(SxptError::UnsupportedVersion(2))
        );

        // Truncated input
        assert_eq!(
            PerfTraceRing::import_sxpt(&blob[..10]).err(),
            Some(SxptError::Truncated)
        );
    }

    #[test]
    fn test_sxpt_v1_rejects_invalid_tag_and_phase() {
        // Craft a 1-event payload with invalid event tag = 99 and valid CRC
        let mut buf = vec![];
        buf.extend_from_slice(&SXPT_MAGIC);
        buf.extend_from_slice(&SXPT_VERSION.to_le_bytes());
        buf.extend_from_slice(&SXPT_FLAG_CRC32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.push(99u8);
        let crc = crc32_ieee(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());

        assert_eq!(
            PerfTraceRing::import_sxpt(&buf).err(),
            Some(SxptError::InvalidEventTag(99))
        );
    }
}
