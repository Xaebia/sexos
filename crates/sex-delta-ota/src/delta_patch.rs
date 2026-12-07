// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Deterministic binary delta patcher (`SXDP` v1) with rolling-window diffing
//! and fail-closed verification (source SHA-256, bounds/overflow checks,
//! zip-bomb cap, and target SHA-256 verification).

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use crate::tuf_manifest::{ct_eq_32, sha256, SHA256_LEN};

/// Binary magic header for SexOS Delta Patches (`SXDP`).
pub const SXDP_MAGIC: [u8; 4] = *b"SXDP";

/// Supported `SXDP` wire format version.
pub const SXDP_VERSION: u16 = 1;

/// Fixed `SXDP` v1 header length in bytes:
/// 4 (magic) + 2 (version) + 2 (flags) + 32 (src_sha) + 32 (dst_sha) + 8 (expected_len) + 4 (op_count).
pub const SXDP_HEADER_LEN: usize = 84;

/// Wire tag for `DeltaOp::Copy`.
const OP_TAG_COPY: u8 = 0x01;

/// Wire tag for `DeltaOp::Insert`.
const OP_TAG_INSERT: u8 = 0x02;

/// Fixed rolling-window block size in bytes for delta indexing.
const BLOCK_SIZE: usize = 64;

/// Polynomial rolling hash base (coprime to 2^64).
const ROLL_BASE: u64 = 257;

/// Maximum source offsets retained per rolling-hash bucket to bound worst-case time.
const MAX_BUCKET_OFFSETS: usize = 4;

/// Single instruction in an `SXDP` v1 delta stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeltaOp {
    /// Copy `len` bytes starting at `src_offset` from the verified source image.
    Copy { src_offset: u64, len: u32 },
    /// Insert literal bytes into the target image.
    Insert(Vec<u8>),
}

/// Decoded `SXDP` v1 binary delta patch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaPatch {
    pub source_sha256: [u8; SHA256_LEN],
    pub target_sha256: [u8; SHA256_LEN],
    pub expected_target_len: u64,
    pub ops: Vec<DeltaOp>,
}

/// Errors produced by `SXDP` v1 delta encoding, decoding, or application.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeltaError {
    /// Wire buffer is shorter than required.
    TruncatedWire,
    /// Trailing unparsed bytes present in wire buffer.
    TrailingBytes,
    /// Magic bytes did not match `SXDP`.
    InvalidMagic,
    /// Unsupported wire format version.
    UnsupportedVersion(u16),
    /// Non-zero reserved flags field.
    InvalidFlags(u16),
    /// Unknown instruction opcode tag.
    InvalidOpTag(u8),
    /// Operation count exceeds what can physically fit in the wire buffer or `u32::MAX`.
    InvalidOpCount(u32),
    /// Insert payload exceeds `u32::MAX`.
    InsertTooLarge(usize),
    /// Source image SHA-256 did not match `source_sha256` before patching.
    SourceHashMismatch,
    /// Copy instruction references out-of-bounds or overflowing source range.
    CopyOutOfBounds {
        src_offset: u64,
        len: u32,
        source_len: usize,
    },
    /// Output length would exceed `max_output_bytes` (zip-bomb protection).
    OutputLimitExceeded { requested: u64, max: usize },
    /// Produced output length does not match `expected_target_len`.
    TargetLengthMismatch { expected: u64, actual: u64 },
    /// Final patched output SHA-256 did not match `target_sha256`.
    TargetHashMismatch,
}

impl DeltaPatch {
    /// Encodes the patch into `SXDP` v1 binary wire format.
    pub fn encode(&self) -> Result<Vec<u8>, DeltaError> {
        let op_count =
            u32::try_from(self.ops.len()).map_err(|_| DeltaError::InvalidOpCount(u32::MAX))?;

        let mut out = Vec::with_capacity(SXDP_HEADER_LEN + self.ops.len() * 13);
        out.extend_from_slice(&SXDP_MAGIC);
        out.extend_from_slice(&SXDP_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&self.source_sha256);
        out.extend_from_slice(&self.target_sha256);
        out.extend_from_slice(&self.expected_target_len.to_le_bytes());
        out.extend_from_slice(&op_count.to_le_bytes());

        for op in &self.ops {
            match op {
                DeltaOp::Copy { src_offset, len } => {
                    out.push(OP_TAG_COPY);
                    out.extend_from_slice(&src_offset.to_le_bytes());
                    out.extend_from_slice(&len.to_le_bytes());
                }
                DeltaOp::Insert(data) => {
                    let len = u32::try_from(data.len())
                        .map_err(|_| DeltaError::InsertTooLarge(data.len()))?;
                    out.push(OP_TAG_INSERT);
                    out.extend_from_slice(&len.to_le_bytes());
                    out.extend_from_slice(data);
                }
            }
        }

        Ok(out)
    }

    /// Decodes an `SXDP` v1 binary delta patch with strict bounds checks.
    pub fn decode(bytes: &[u8]) -> Result<Self, DeltaError> {
        if bytes.len() < SXDP_HEADER_LEN {
            return Err(DeltaError::TruncatedWire);
        }

        let mut cursor = 0usize;
        if bytes[0..4] != SXDP_MAGIC {
            return Err(DeltaError::InvalidMagic);
        }
        cursor += 4;

        let version = read_u16_le(bytes, &mut cursor)?;
        if version != SXDP_VERSION {
            return Err(DeltaError::UnsupportedVersion(version));
        }

        let flags = read_u16_le(bytes, &mut cursor)?;
        if flags != 0 {
            return Err(DeltaError::InvalidFlags(flags));
        }

        let source_sha256 = read_hash32(bytes, &mut cursor)?;
        let target_sha256 = read_hash32(bytes, &mut cursor)?;
        let expected_target_len = read_u64_le(bytes, &mut cursor)?;
        let op_count = read_u32_le(bytes, &mut cursor)?;

        // Minimum wire size of any op is 5 bytes (Insert with len=0: 1 tag + 4 len).
        let remaining = bytes.len() - cursor;
        if (op_count as usize) > remaining / 5 {
            return Err(DeltaError::InvalidOpCount(op_count));
        }

        let mut ops = Vec::with_capacity(op_count as usize);
        for _ in 0..op_count {
            let tag = read_u8(bytes, &mut cursor)?;
            match tag {
                OP_TAG_COPY => {
                    let src_offset = read_u64_le(bytes, &mut cursor)?;
                    let len = read_u32_le(bytes, &mut cursor)?;
                    ops.push(DeltaOp::Copy { src_offset, len });
                }
                OP_TAG_INSERT => {
                    let len = read_u32_le(bytes, &mut cursor)? as usize;
                    let end = cursor.checked_add(len).ok_or(DeltaError::TruncatedWire)?;
                    if end > bytes.len() {
                        return Err(DeltaError::TruncatedWire);
                    }
                    ops.push(DeltaOp::Insert(bytes[cursor..end].to_vec()));
                    cursor = end;
                }
                other => return Err(DeltaError::InvalidOpTag(other)),
            }
        }

        if cursor != bytes.len() {
            return Err(DeltaError::TrailingBytes);
        }

        Ok(Self {
            source_sha256,
            target_sha256,
            expected_target_len,
            ops,
        })
    }
}

/// Computes `ROLL_BASE^(BLOCK_SIZE - 1) mod 2^64`.
const fn roll_high_pow() -> u64 {
    let mut acc = 1u64;
    let mut i = 1usize;
    while i < BLOCK_SIZE {
        acc = acc.wrapping_mul(ROLL_BASE);
        i += 1;
    }
    acc
}

const ROLL_HIGH_POW: u64 = roll_high_pow();

/// Computes the polynomial rolling hash over a `BLOCK_SIZE`-byte window.
fn window_hash(window: &[u8]) -> u64 {
    let mut h = 0u64;
    for &b in window {
        h = h.wrapping_mul(ROLL_BASE).wrapping_add(b as u64);
    }
    h
}

/// Advances a rolling hash by one byte: removes `out_byte`, appends `in_byte`.
#[inline]
fn roll_step(hash: u64, out_byte: u8, in_byte: u8) -> u64 {
    hash.wrapping_sub((out_byte as u64).wrapping_mul(ROLL_HIGH_POW))
        .wrapping_mul(ROLL_BASE)
        .wrapping_add(in_byte as u64)
}

/// Pushes a `Copy` op, coalescing with the previous `Copy` if contiguous and within `u32::MAX`.
fn push_copy(ops: &mut Vec<DeltaOp>, src_offset: u64, len: u32) {
    if len == 0 {
        return;
    }
    if let Some(DeltaOp::Copy {
        src_offset: prev_off,
        len: prev_len,
    }) = ops.last_mut()
    {
        if prev_off.checked_add(*prev_len as u64) == Some(src_offset) {
            if let Some(combined) = prev_len.checked_add(len) {
                *prev_len = combined;
                return;
            }
        }
    }
    ops.push(DeltaOp::Copy { src_offset, len });
}

/// Flushes buffered literal bytes into one or more `DeltaOp::Insert` ops.
fn flush_insert(ops: &mut Vec<DeltaOp>, insert_buf: &mut Vec<u8>) {
    if insert_buf.is_empty() {
        return;
    }
    let data = core::mem::take(insert_buf);
    ops.push(DeltaOp::Insert(data));
}

/// Produces a deterministic `DeltaPatch` transforming `old_bytes` into `new_bytes`.
pub fn create_delta_patch(old_bytes: &[u8], new_bytes: &[u8]) -> DeltaPatch {
    let source_sha256 = sha256(old_bytes);
    let target_sha256 = sha256(new_bytes);
    let expected_target_len = new_bytes.len() as u64;

    if new_bytes.is_empty() {
        return DeltaPatch {
            source_sha256,
            target_sha256,
            expected_target_len: 0,
            ops: Vec::new(),
        };
    }

    if old_bytes.len() < BLOCK_SIZE || new_bytes.len() < BLOCK_SIZE {
        return DeltaPatch {
            source_sha256,
            target_sha256,
            expected_target_len,
            ops: alloc::vec![DeltaOp::Insert(new_bytes.to_vec())],
        };
    }

    // Index non-overlapping fixed-stride blocks of `old_bytes`.
    let mut index: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    let mut off = 0usize;
    while off + BLOCK_SIZE <= old_bytes.len() {
        let h = window_hash(&old_bytes[off..off + BLOCK_SIZE]);
        let bucket = index.entry(h).or_default();
        if bucket.len() < MAX_BUCKET_OFFSETS {
            bucket.push(off);
        }
        off += BLOCK_SIZE;
    }

    let mut ops: Vec<DeltaOp> = Vec::new();
    let mut insert_buf: Vec<u8> = Vec::new();
    let mut pos = 0usize;
    let mut current_hash: Option<u64> = None;

    while pos + BLOCK_SIZE <= new_bytes.len() {
        let h = match current_hash {
            Some(prev) => prev,
            None => window_hash(&new_bytes[pos..pos + BLOCK_SIZE]),
        };

        let mut best_match: Option<(usize, usize, usize)> = None; // (old_off, back, fwd)
        if let Some(candidates) = index.get(&h) {
            for &cand in candidates {
                if old_bytes[cand..cand + BLOCK_SIZE] == new_bytes[pos..pos + BLOCK_SIZE] {
                    // Extend backward into pending `insert_buf`.
                    let mut back = 0usize;
                    let max_back = insert_buf.len().min(cand);
                    while back < max_back
                        && insert_buf[insert_buf.len() - 1 - back] == old_bytes[cand - 1 - back]
                    {
                        back += 1;
                    }

                    // Extend forward greedily.
                    let mut fwd = BLOCK_SIZE;
                    let max_fwd = (old_bytes.len() - cand)
                        .min(new_bytes.len() - pos)
                        .min((u32::MAX as usize).saturating_sub(back));
                    while fwd < max_fwd && old_bytes[cand + fwd] == new_bytes[pos + fwd] {
                        fwd += 1;
                    }

                    let total = back + fwd;
                    let is_better = match best_match {
                        None => true,
                        Some((_, prev_back, prev_fwd)) => total > prev_back + prev_fwd,
                    };
                    if is_better {
                        best_match = Some((cand, back, fwd));
                    }
                }
            }
        }

        if let Some((cand, back, fwd)) = best_match {
            let new_insert_len = insert_buf.len() - back;
            insert_buf.truncate(new_insert_len);
            flush_insert(&mut ops, &mut insert_buf);

            let copy_src = (cand - back) as u64;
            let copy_len = (back + fwd) as u32;
            push_copy(&mut ops, copy_src, copy_len);

            pos += fwd;
            current_hash = None;
        } else {
            insert_buf.push(new_bytes[pos]);
            let next_pos = pos + 1;
            if next_pos + BLOCK_SIZE <= new_bytes.len() {
                current_hash = Some(roll_step(h, new_bytes[pos], new_bytes[pos + BLOCK_SIZE]));
            } else {
                current_hash = None;
            }
            pos = next_pos;
        }
    }

    if pos < new_bytes.len() {
        insert_buf.extend_from_slice(&new_bytes[pos..]);
    }
    flush_insert(&mut ops, &mut insert_buf);

    DeltaPatch {
        source_sha256,
        target_sha256,
        expected_target_len,
        ops,
    }
}

/// Produces an `SXDP` v1 binary delta wire payload transforming `old_bytes` into `new_bytes`.
pub fn create_delta(old_bytes: &[u8], new_bytes: &[u8]) -> Vec<u8> {
    let patch = create_delta_patch(old_bytes, new_bytes);
    patch
        .encode()
        .expect("create_delta_patch produces valid SXDP v1 patch")
}

/// Applies an `SXDP` v1 binary delta to `old_bytes` with fail-closed verification.
///
/// Guarantees:
/// 1. Validates `SXDP` v1 wire structure and strict bounds.
/// 2. Enforces `max_output_bytes` zip-bomb cap BEFORE allocating output.
/// 3. Verifies `sha256(old_bytes) == source_sha256` BEFORE patching.
/// 4. Checks every `Copy` offset/length for bounds and arithmetic overflow.
/// 5. Verifies final output length == `expected_target_len` and `sha256(output) == target_sha256`.
pub fn apply_delta(
    old_bytes: &[u8],
    delta_wire: &[u8],
    max_output_bytes: usize,
) -> Result<Vec<u8>, DeltaError> {
    let patch = DeltaPatch::decode(delta_wire)?;

    // 1. Zip-bomb cap check before allocating.
    if patch.expected_target_len > max_output_bytes as u64 {
        return Err(DeltaError::OutputLimitExceeded {
            requested: patch.expected_target_len,
            max: max_output_bytes,
        });
    }
    let expected_len = usize::try_from(patch.expected_target_len).map_err(|_| {
        DeltaError::OutputLimitExceeded {
            requested: patch.expected_target_len,
            max: max_output_bytes,
        }
    })?;

    // 2. Verify source image digest before executing any copy/insert ops.
    let actual_source_sha = sha256(old_bytes);
    if !ct_eq_32(&actual_source_sha, &patch.source_sha256) {
        return Err(DeltaError::SourceHashMismatch);
    }

    // 3. Execute instruction stream with strict bounds and overflow checks.
    let mut output = Vec::with_capacity(expected_len);
    for op in &patch.ops {
        match op {
            DeltaOp::Copy { src_offset, len } => {
                let start = usize::try_from(*src_offset).map_err(|_| DeltaError::CopyOutOfBounds {
                    src_offset: *src_offset,
                    len: *len,
                    source_len: old_bytes.len(),
                })?;
                let copy_len = *len as usize;
                let end = start.checked_add(copy_len).ok_or(DeltaError::CopyOutOfBounds {
                    src_offset: *src_offset,
                    len: *len,
                    source_len: old_bytes.len(),
                })?;
                if end > old_bytes.len() {
                    return Err(DeltaError::CopyOutOfBounds {
                        src_offset: *src_offset,
                        len: *len,
                        source_len: old_bytes.len(),
                    });
                }

                let next_out_len =
                    output
                        .len()
                        .checked_add(copy_len)
                        .ok_or(DeltaError::OutputLimitExceeded {
                            requested: u64::MAX,
                            max: max_output_bytes,
                        })?;
                if next_out_len > max_output_bytes {
                    return Err(DeltaError::OutputLimitExceeded {
                        requested: next_out_len as u64,
                        max: max_output_bytes,
                    });
                }
                if next_out_len > expected_len {
                    return Err(DeltaError::TargetLengthMismatch {
                        expected: patch.expected_target_len,
                        actual: next_out_len as u64,
                    });
                }
                output.extend_from_slice(&old_bytes[start..end]);
            }
            DeltaOp::Insert(data) => {
                let next_out_len =
                    output
                        .len()
                        .checked_add(data.len())
                        .ok_or(DeltaError::OutputLimitExceeded {
                            requested: u64::MAX,
                            max: max_output_bytes,
                        })?;
                if next_out_len > max_output_bytes {
                    return Err(DeltaError::OutputLimitExceeded {
                        requested: next_out_len as u64,
                        max: max_output_bytes,
                    });
                }
                if next_out_len > expected_len {
                    return Err(DeltaError::TargetLengthMismatch {
                        expected: patch.expected_target_len,
                        actual: next_out_len as u64,
                    });
                }
                output.extend_from_slice(data);
            }
        }
    }

    // 4. Verify exact target length and SHA-256 digest before returning.
    if output.len() != expected_len {
        return Err(DeltaError::TargetLengthMismatch {
            expected: patch.expected_target_len,
            actual: output.len() as u64,
        });
    }

    let actual_target_sha = sha256(&output);
    if !ct_eq_32(&actual_target_sha, &patch.target_sha256) {
        return Err(DeltaError::TargetHashMismatch);
    }

    Ok(output)
}

fn read_u8(bytes: &[u8], cursor: &mut usize) -> Result<u8, DeltaError> {
    if *cursor >= bytes.len() {
        return Err(DeltaError::TruncatedWire);
    }
    let val = bytes[*cursor];
    *cursor += 1;
    Ok(val)
}

fn read_u16_le(bytes: &[u8], cursor: &mut usize) -> Result<u16, DeltaError> {
    let end = cursor.checked_add(2).ok_or(DeltaError::TruncatedWire)?;
    if end > bytes.len() {
        return Err(DeltaError::TruncatedWire);
    }
    let val = u16::from_le_bytes([bytes[*cursor], bytes[*cursor + 1]]);
    *cursor = end;
    Ok(val)
}

fn read_u32_le(bytes: &[u8], cursor: &mut usize) -> Result<u32, DeltaError> {
    let end = cursor.checked_add(4).ok_or(DeltaError::TruncatedWire)?;
    if end > bytes.len() {
        return Err(DeltaError::TruncatedWire);
    }
    let val = u32::from_le_bytes([
        bytes[*cursor],
        bytes[*cursor + 1],
        bytes[*cursor + 2],
        bytes[*cursor + 3],
    ]);
    *cursor = end;
    Ok(val)
}

fn read_u64_le(bytes: &[u8], cursor: &mut usize) -> Result<u64, DeltaError> {
    let end = cursor.checked_add(8).ok_or(DeltaError::TruncatedWire)?;
    if end > bytes.len() {
        return Err(DeltaError::TruncatedWire);
    }
    let val = u64::from_le_bytes([
        bytes[*cursor],
        bytes[*cursor + 1],
        bytes[*cursor + 2],
        bytes[*cursor + 3],
        bytes[*cursor + 4],
        bytes[*cursor + 5],
        bytes[*cursor + 6],
        bytes[*cursor + 7],
    ]);
    *cursor = end;
    Ok(val)
}

fn read_hash32(bytes: &[u8], cursor: &mut usize) -> Result<[u8; SHA256_LEN], DeltaError> {
    let end = cursor.checked_add(SHA256_LEN).ok_or(DeltaError::TruncatedWire)?;
    if end > bytes.len() {
        return Err(DeltaError::TruncatedWire);
    }
    let mut out = [0u8; SHA256_LEN];
    out.copy_from_slice(&bytes[*cursor..end]);
    *cursor = end;
    Ok(out)
}
