// SPDX-License-Identifier: GPL-3.0-only
//! Direct GGUF weight loader adapter composing with `sex-elope`.
//!
//! Plans tensor byte ranges into 16 MiB / 32 MiB `BLOCK`-aligned `Elope` chunks and
//! routes unaligned prefixes/tails, unsupported hardware, or `Elope` checksum/read
//! errors cleanly back through `copy.comp` staging so `#1704` integrity is preserved.

use sex_elope::{Elope, Error as ElopeError, Source, BLOCK, SLOT_MAX};
use sex_satin::device::{Buffer, Device, Queue};

/// Supported `Elope` direct-transfer chunk sizes (all whole multiples of [`BLOCK`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElopeChunkSize {
    MiB16,
    MiB32,
}

impl ElopeChunkSize {
    /// Chunk ceiling in bytes (16 MiB or 32 MiB = [`SLOT_MAX`]).
    pub const fn bytes(self) -> u64 {
        match self {
            Self::MiB16 => SLOT_MAX / 2,
            Self::MiB32 => SLOT_MAX,
        }
    }
}

/// Reason a segment fell back to `copy.comp` host staging.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FallbackReason {
    UnsupportedHardware,
    UnalignedSource,
    UnalignedTarget,
    SubBlockTail,
    ChecksumMismatch,
}

/// Planned route for one contiguous slice of a tensor upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferRoute {
    /// Direct drive-to-VRAM transfer via `sex_elope::Elope::load`.
    ElopeDirect,
    /// Host-staged transfer via `copy.comp`.
    CopyStaging(FallbackReason),
}

/// One segment inside a tensor's upload plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransferSegment {
    pub file_offset: u64,
    pub vram_offset: u64,
    pub len: u64,
    pub route: TransferRoute,
}

/// Exact telemetry tracked across all tensor uploads for a model load.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ElopeLoadStats {
    pub elope_chunks: u64,
    pub elope_bytes: u64,
    pub fallback_bytes: u64,
    pub extra_cpu_copies_avoided: u64,
    pub checksum_fallbacks: u64,
    pub read_fallbacks: u64,
    pub alignment_fallbacks: u64,
    pub unsupported_hw_fallbacks: u64,
}

/// Validates inputs and computes the segment plan shape without allocating.
#[derive(Clone, Copy, Debug)]
enum TransferPlanKind {
    Empty,
    Single(TransferSegment),
    Split {
        file_offset: u64,
        head_len: u64,
        whole_body: u64,
        tail_len: u64,
        max_chunk_bytes: u64,
        segment_count: usize,
    },
}

fn classify_tensor_transfer(
    file_offset: u64,
    byte_len: u64,
    vram_va: u64,
    max_chunk_bytes: u64,
    hardware_supported: bool,
) -> Result<TransferPlanKind, String> {
    if max_chunk_bytes == 0 || max_chunk_bytes > SLOT_MAX || max_chunk_bytes % BLOCK != 0 {
        return Err(format!(
            "invalid Elope max_chunk_bytes={max_chunk_bytes} (expected multiple of {BLOCK} in 1..={SLOT_MAX})"
        ));
    }
    if byte_len == 0 {
        return Ok(TransferPlanKind::Empty);
    }
    file_offset
        .checked_add(byte_len)
        .ok_or_else(|| "tensor file range u64 overflow".to_string())?;
    vram_va
        .checked_add(byte_len)
        .ok_or_else(|| "tensor VRAM range u64 overflow".to_string())?;

    if !hardware_supported {
        return Ok(TransferPlanKind::Single(TransferSegment {
            file_offset,
            vram_offset: 0,
            len: byte_len,
            route: TransferRoute::CopyStaging(FallbackReason::UnsupportedHardware),
        }));
    }

    if vram_va % 16 != 0 {
        return Ok(TransferPlanKind::Single(TransferSegment {
            file_offset,
            vram_offset: 0,
            len: byte_len,
            route: TransferRoute::CopyStaging(FallbackReason::UnalignedTarget),
        }));
    }

    let head_len = if file_offset % BLOCK == 0 {
        0
    } else {
        (BLOCK - (file_offset % BLOCK)).min(byte_len)
    };

    let body_total = byte_len - head_len;
    // `Elope::load` and `copy.comp` storage buffers require 16-byte `Root` alignment and `offset % BLOCK == 0`.
    let body_vram_va = vram_va
        .checked_add(head_len)
        .ok_or_else(|| "tensor VRAM body offset overflow".to_string())?;
    if body_total < BLOCK || body_vram_va % 16 != 0 {
        let reason = if head_len > 0 && body_vram_va % 16 != 0 {
            FallbackReason::UnalignedTarget
        } else if head_len > 0 {
            FallbackReason::UnalignedSource
        } else {
            FallbackReason::SubBlockTail
        };
        return Ok(TransferPlanKind::Single(TransferSegment {
            file_offset,
            vram_offset: 0,
            len: byte_len,
            route: TransferRoute::CopyStaging(reason),
        }));
    }

    let whole_body = body_total & !(BLOCK - 1);
    let tail_len = body_total - whole_body;
    let body_chunks = whole_body.div_ceil(max_chunk_bytes);
    let total_chunks_u64 = body_chunks
        .checked_add(u64::from(head_len > 0))
        .and_then(|n| n.checked_add(u64::from(tail_len > 0)))
        .ok_or_else(|| "transfer segment count overflow".to_string())?;
    let segment_count = usize::try_from(total_chunks_u64)
        .map_err(|_| "transfer segment count exceeds addressable usize".to_string())?;

    Ok(TransferPlanKind::Split {
        file_offset,
        head_len,
        whole_body,
        tail_len,
        max_chunk_bytes,
        segment_count,
    })
}

/// Visits every planned [`TransferSegment`] in order with zero heap allocations.
fn visit_transfer_segments<F>(kind: TransferPlanKind, mut visit: F) -> Result<(), String>
where
    F: FnMut(TransferSegment) -> Result<(), String>,
{
    match kind {
        TransferPlanKind::Empty => Ok(()),
        TransferPlanKind::Single(seg) => visit(seg),
        TransferPlanKind::Split {
            file_offset,
            head_len,
            whole_body,
            tail_len,
            max_chunk_bytes,
            ..
        } => {
            if head_len > 0 {
                visit(TransferSegment {
                    file_offset,
                    vram_offset: 0,
                    len: head_len,
                    route: TransferRoute::CopyStaging(FallbackReason::UnalignedSource),
                })?;
            }

            let body_file_base = file_offset + head_len;
            let mut done = 0u64;
            while done < whole_body {
                let take = (whole_body - done).min(max_chunk_bytes);
                visit(TransferSegment {
                    file_offset: body_file_base + done,
                    vram_offset: head_len + done,
                    len: take,
                    route: TransferRoute::ElopeDirect,
                })?;
                done += take;
            }

            if tail_len > 0 {
                visit(TransferSegment {
                    file_offset: body_file_base + whole_body,
                    vram_offset: head_len + whole_body,
                    len: tail_len,
                    route: TransferRoute::CopyStaging(FallbackReason::SubBlockTail),
                })?;
            }
            Ok(())
        }
    }
}

/// Plans how `[file_offset, file_offset + byte_len)` targeting `vram_va` is streamed
/// through `Elope` (16/32 MiB aligned chunks) and `copy.comp` fallback segments.
pub fn plan_tensor_transfer(
    file_offset: u64,
    byte_len: u64,
    vram_va: u64,
    chunk_size: ElopeChunkSize,
    hardware_supported: bool,
) -> Result<Vec<TransferSegment>, String> {
    plan_tensor_transfer_bytes(
        file_offset,
        byte_len,
        vram_va,
        chunk_size.bytes(),
        hardware_supported,
    )
}

/// Like [`plan_tensor_transfer`], taking an explicit `BLOCK`-aligned `max_chunk_bytes`
/// (`BLOCK..=SLOT_MAX`).
pub fn plan_tensor_transfer_bytes(
    file_offset: u64,
    byte_len: u64,
    vram_va: u64,
    max_chunk_bytes: u64,
    hardware_supported: bool,
) -> Result<Vec<TransferSegment>, String> {
    let kind = classify_tensor_transfer(
        file_offset,
        byte_len,
        vram_va,
        max_chunk_bytes,
        hardware_supported,
    )?;
    let cap = match kind {
        TransferPlanKind::Empty => return Ok(Vec::new()),
        TransferPlanKind::Single(_) => 1,
        TransferPlanKind::Split { segment_count, .. } => segment_count,
    };
    let mut segments = Vec::new();
    segments
        .try_reserve_exact(cap)
        .map_err(|_| format!("failed to allocate transfer plan for {cap} segments"))?;
    visit_transfer_segments(kind, |seg| {
        segments.push(seg);
        Ok(())
    })?;
    Ok(segments)
}

/// Composes `sex_elope::Elope` with `zebra-satin`'s existing `copy.comp` staging fallback.
pub struct ElopeWeightLoader {
    elope: Option<Elope>,
    chunk_size: ElopeChunkSize,
    max_chunk_bytes: u64,
    staging_bytes: u64,
    stats: ElopeLoadStats,
}

impl ElopeWeightLoader {
    /// Creates an adapter over an optional [`Elope`] instance (constructed from
    /// `sex-elope` pinned slots) and the fallback `copy.comp` staging capacity.
    pub fn new(elope: Option<Elope>, chunk_size: ElopeChunkSize, staging_bytes: u64) -> Self {
        Self {
            elope,
            chunk_size,
            max_chunk_bytes: chunk_size.bytes(),
            staging_bytes: staging_bytes.max(BLOCK),
            stats: ElopeLoadStats::default(),
        }
    }

    /// Creates an adapter with an explicit `BLOCK`-aligned chunk ceiling (`BLOCK..=SLOT_MAX`).
    pub fn with_chunk_bytes(
        elope: Option<Elope>,
        max_chunk_bytes: u64,
        staging_bytes: u64,
    ) -> Result<Self, String> {
        if max_chunk_bytes == 0 || max_chunk_bytes > SLOT_MAX || max_chunk_bytes % BLOCK != 0 {
            return Err(format!(
                "invalid Elope max_chunk_bytes={max_chunk_bytes} (expected multiple of {BLOCK} in 1..={SLOT_MAX})"
            ));
        }
        Ok(Self {
            elope,
            chunk_size: if max_chunk_bytes <= ElopeChunkSize::MiB16.bytes() {
                ElopeChunkSize::MiB16
            } else {
                ElopeChunkSize::MiB32
            },
            max_chunk_bytes,
            staging_bytes: staging_bytes.max(BLOCK),
            stats: ElopeLoadStats::default(),
        })
    }

    pub fn stats(&self) -> ElopeLoadStats {
        self.stats
    }

    pub fn chunk_size(&self) -> ElopeChunkSize {
        self.chunk_size
    }

    pub fn max_chunk_bytes(&self) -> u64 {
        self.max_chunk_bytes
    }

    pub fn close<Q: Queue>(self, dev: &mut Device<Q>) -> Result<(), String> {
        if let Some(elope) = self.elope {
            elope.close(dev).map_err(|e| format!("elope close: {e:?}"))?;
        }
        Ok(())
    }

    /// Streams a tensor at `file_offset` (or host fallback `bytes`) into VRAM `dst`.
    ///
    /// Uses `Elope` for aligned chunks when `elope` + `source` are available; routes
    /// unaligned regions, unsupported hardware, or `Elope` checksum/read errors through
    /// `fallback_copy` (`copy.comp` staging) while keeping exact telemetry. GPU hardware
    /// faults (`ElopeError::Gpu`) are propagated immediately without fallback writes.
    pub fn stream_tensor<Q: Queue, S: Source, F>(
        &mut self,
        dev: &mut Device<Q>,
        mut source: Option<&mut S>,
        file_offset: Option<u64>,
        dst: Buffer,
        bytes: &[u8],
        mut fallback_copy: F,
    ) -> Result<(), String>
    where
        F: FnMut(&mut Device<Q>, Buffer, &[u8]) -> Result<(), String>,
    {
        let byte_len = bytes.len() as u64;
        if byte_len == 0 {
            return Ok(());
        }
        dst.va
            .checked_add(dst.bytes)
            .ok_or_else(|| "VRAM destination buffer VA range overflow".to_string())?;
        let padded_len = byte_len
            .checked_next_multiple_of(4)
            .ok_or_else(|| "tensor byte_len u64 overflow".to_string())?;
        if byte_len > dst.bytes || padded_len > dst.bytes {
            return Err(format!(
                "undersized VRAM destination buffer: need {padded_len} bytes (for {byte_len}-byte tensor), got {}",
                dst.bytes
            ));
        }

        let hw_ok = self.elope.is_some() && source.is_some() && file_offset.is_some();
        let f_off = file_offset.unwrap_or(0);
        let plan_kind =
            classify_tensor_transfer(f_off, byte_len, dst.va, self.max_chunk_bytes, hw_ok)?;

        visit_transfer_segments(plan_kind, |seg| {
            let seg_padded = seg
                .len
                .checked_next_multiple_of(4)
                .ok_or_else(|| "segment length u64 overflow".to_string())?;
            let seg_end = seg
                .vram_offset
                .checked_add(seg_padded)
                .ok_or_else(|| "segment VRAM offset overflow".to_string())?;
            if seg_end > dst.bytes {
                return Err(format!(
                    "segment exceeds VRAM destination buffer: end {seg_end} > dst.bytes {}",
                    dst.bytes
                ));
            }
            let seg_va = dst
                .va
                .checked_add(seg.vram_offset)
                .ok_or_else(|| "segment VRAM VA overflow".to_string())?;
            let start = usize::try_from(seg.vram_offset)
                .map_err(|_| "segment host start offset overflow".to_string())?;
            let seg_len_usize = usize::try_from(seg.len)
                .map_err(|_| "segment host length overflow".to_string())?;
            let end = start
                .checked_add(seg_len_usize)
                .ok_or_else(|| "segment host end offset overflow".to_string())?;
            let seg_bytes = bytes
                .get(start..end)
                .ok_or_else(|| "segment host slice out of bounds".to_string())?;
            let seg_dst = Buffer {
                va: seg_va,
                bytes: seg_padded,
            };

            match seg.route {
                TransferRoute::ElopeDirect => {
                    let res = match (self.elope.as_mut(), source.as_deref_mut()) {
                        (Some(elope), Some(src)) => {
                            elope.load(dev, src, seg.file_offset, seg.len, seg_dst)
                        }
                        _ => Err(ElopeError::Layout),
                    };
                    match res {
                        Ok(_report) => {
                            self.stats.elope_chunks = self.stats.elope_chunks.saturating_add(1);
                            self.stats.elope_bytes = self.stats.elope_bytes.saturating_add(seg.len);
                            self.stats.extra_cpu_copies_avoided = self
                                .stats
                                .extra_cpu_copies_avoided
                                .saturating_add(seg.len.div_ceil(self.staging_bytes));
                        }
                        Err(err) => {
                            // Propagate GPU faults immediately; do not attempt fallback on a broken GPU.
                            match err {
                                ElopeError::Gpu(gpu_err) => {
                                    return Err(format!(
                                        "GPU fault during Elope transfer: {gpu_err:?}"
                                    ));
                                }
                                ElopeError::Corrupt { .. } => {
                                    self.stats.checksum_fallbacks =
                                        self.stats.checksum_fallbacks.saturating_add(1);
                                }
                                ElopeError::Read { .. } | ElopeError::Short { .. } => {
                                    self.stats.read_fallbacks =
                                        self.stats.read_fallbacks.saturating_add(1);
                                }
                                ElopeError::Layout => {
                                    self.stats.alignment_fallbacks =
                                        self.stats.alignment_fallbacks.saturating_add(1);
                                }
                            }
                            fallback_copy(dev, seg_dst, seg_bytes)?;
                            self.stats.fallback_bytes =
                                self.stats.fallback_bytes.saturating_add(seg.len);
                        }
                    }
                }
                TransferRoute::CopyStaging(reason) => {
                    match reason {
                        FallbackReason::UnsupportedHardware => {
                            self.stats.unsupported_hw_fallbacks =
                                self.stats.unsupported_hw_fallbacks.saturating_add(1);
                        }
                        FallbackReason::UnalignedSource
                        | FallbackReason::UnalignedTarget
                        | FallbackReason::SubBlockTail => {
                            self.stats.alignment_fallbacks =
                                self.stats.alignment_fallbacks.saturating_add(1);
                        }
                        FallbackReason::ChecksumMismatch => {
                            self.stats.checksum_fallbacks =
                                self.stats.checksum_fallbacks.saturating_add(1);
                        }
                    }
                    fallback_copy(dev, seg_dst, seg_bytes)?;
                    self.stats.fallback_bytes = self.stats.fallback_bytes.saturating_add(seg.len);
                }
            }
            Ok(())
        })
    }
}
