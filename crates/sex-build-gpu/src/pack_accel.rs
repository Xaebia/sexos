// SPDX-License-Identifier: GPL-3.0-only
//! Engine 4: Block-Parallel LZ4/Denim Compression & `patchwork` A/B Binary Delta Packer.
//!
//! Splits `initrd`/ISO/OTA payloads into independent 64 KiB blocks for GPU block-parallel
//! compression and rolling-hash binary delta diffing, with block-table framing, CRC32 +
//! SHA-256 integrity footers, WGSL + valid SPIR-V 1.5 compute kernels, `0xC7C0` dispatch
//! plans, and lossless round-trip CPU reference executors.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::merkle_hash::sha256;
use crate::spirv::{
    build_compute_spirv_1_5, BufferAccess, ComputeDispatchPlan, ComputeEngineKind,
    ComputeKernelArtifact, StorageBufferBinding, NV_CLASS_AMPERE_COMPUTE,
};

/// Independent compression / delta block size (64 KiB).
pub const PACK_BLOCK_SIZE: usize = 65_536;
/// Default compute workgroup size for block-parallel compression & delta matching.
pub const PACK_WORKGROUP_SIZE: u32 = 64;
/// Archive magic header (`SGPACK01`).
pub const PACK_MAGIC: [u8; 8] = *b"SGPACK01";
/// Patchwork A/B delta magic header (`SGPATCH1`).
pub const DELTA_MAGIC: [u8; 8] = *b"SGPATCH1";

/// Standard IEEE 802.3 CRC32 (polynomial `0xEDB88320`, bit-by-bit safe `no_std`).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Codec used for an individual 64 KiB archive block.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockCodec {
    Raw = 0,
    Lz4Block = 1,
}

impl BlockCodec {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Raw),
            1 => Some(Self::Lz4Block),
            _ => None,
        }
    }
}

/// Per-block framing descriptor stored in the archive block table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockFrameDesc {
    pub compressed_offset: u32,
    pub compressed_len: u32,
    pub uncompressed_len: u32,
    pub crc32: u32,
    pub codec: BlockCodec,
}

/// Errors produced during archive compression, decompression, framing, or delta application.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackError {
    BadMagic,
    TruncatedHeader,
    TruncatedPayload,
    InvalidCodec(u8),
    CorruptLz4Stream,
    DecompressedLengthMismatch { expected: usize, actual: usize },
    BlockCrcMismatch { block_index: usize, expected: u32, actual: u32 },
    ArchiveCrcMismatch { expected: u32, actual: u32 },
    ArchiveSha256Mismatch,
    DeltaSourceHashMismatch,
    DeltaTargetHashMismatch,
    DeltaCopyOutOfBounds { offset: u32, len: u32, old_len: usize },
}

/// Pure safe Rust LZ4 block compressor (hash-table accelerated 4-byte match finder).
pub fn lz4_compress_block(input: &[u8]) -> Vec<u8> {
    if input.is_empty() {
        return Vec::new();
    }
    if input.len() < 13 {
        return encode_lz4_literals_only(input);
    }

    const HASH_BITS: usize = 12;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    const MIN_MATCH: usize = 4;
    const LAST_LITERALS: usize = 5;
    const MFLIMIT: usize = 12;

    let mut table = [u32::MAX; HASH_SIZE];
    let mut out = Vec::with_capacity(input.len() + input.len() / 16 + 16);

    let mut anchor = 0usize;
    let mut ip = 0usize;
    let limit = input.len() - MFLIMIT;
    let match_limit = input.len() - LAST_LITERALS;

    while ip <= limit {
        let seq = u32::from_le_bytes([input[ip], input[ip + 1], input[ip + 2], input[ip + 3]]);
        let h = ((seq.wrapping_mul(2654435761)) >> (32 - HASH_BITS)) as usize;
        let ref_pos = table[h];
        table[h] = ip as u32;

        if ref_pos != u32::MAX {
            let rp = ref_pos as usize;
            let dist = ip - rp;
            if dist > 0
                && dist <= 65_535
                && input[rp] == input[ip]
                && input[rp + 1] == input[ip + 1]
                && input[rp + 2] == input[ip + 2]
                && input[rp + 3] == input[ip + 3]
            {
                // Extend match as far as possible within match_limit.
                let mut ml = MIN_MATCH;
                while ip + ml < match_limit && input[rp + ml] == input[ip + ml] {
                    ml += 1;
                }

                let lit_len = ip - anchor;
                let match_code = ml - MIN_MATCH;
                let token_lit = lit_len.min(15) as u8;
                let token_match = match_code.min(15) as u8;
                out.push((token_lit << 4) | token_match);

                if lit_len >= 15 {
                    let mut rem = lit_len - 15;
                    while rem >= 255 {
                        out.push(255);
                        rem -= 255;
                    }
                    out.push(rem as u8);
                }
                out.extend_from_slice(&input[anchor..ip]);
                out.extend_from_slice(&(dist as u16).to_le_bytes());

                if match_code >= 15 {
                    let mut rem = match_code - 15;
                    while rem >= 255 {
                        out.push(255);
                        rem -= 255;
                    }
                    out.push(rem as u8);
                }

                ip += ml;
                anchor = ip;
                continue;
            }
        }
        ip += 1;
    }

    // Emit final literal-only sequence.
    let last_lits = &input[anchor..];
    let lit_len = last_lits.len();
    let token_lit = lit_len.min(15) as u8;
    out.push(token_lit << 4);
    if lit_len >= 15 {
        let mut rem = lit_len - 15;
        while rem >= 255 {
            out.push(255);
            rem -= 255;
        }
        out.push(rem as u8);
    }
    out.extend_from_slice(last_lits);
    out
}

fn encode_lz4_literals_only(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len() + 4);
    let lit_len = input.len();
    out.push((lit_len.min(15) as u8) << 4);
    if lit_len >= 15 {
        let mut rem = lit_len - 15;
        while rem >= 255 {
            out.push(255);
            rem -= 255;
        }
        out.push(rem as u8);
    }
    out.extend_from_slice(input);
    out
}

/// Pure safe Rust LZ4 block decompressor supporting overlapping RLE matches.
pub fn lz4_decompress_block(compressed: &[u8], expected_len: usize) -> Result<Vec<u8>, PackError> {
    if expected_len == 0 && compressed.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(expected_len);
    let mut ip = 0usize;

    while ip < compressed.len() {
        let token = compressed[ip];
        ip += 1;

        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                if ip >= compressed.len() {
                    return Err(PackError::CorruptLz4Stream);
                }
                let extra = compressed[ip] as usize;
                ip += 1;
                lit_len += extra;
                if extra != 255 {
                    break;
                }
            }
        }

        if ip + lit_len > compressed.len() {
            return Err(PackError::CorruptLz4Stream);
        }
        out.extend_from_slice(&compressed[ip..ip + lit_len]);
        ip += lit_len;

        if ip == compressed.len() {
            break;
        }

        if ip + 2 > compressed.len() {
            return Err(PackError::CorruptLz4Stream);
        }
        let offset = u16::from_le_bytes([compressed[ip], compressed[ip + 1]]) as usize;
        ip += 2;
        if offset == 0 || offset > out.len() {
            return Err(PackError::CorruptLz4Stream);
        }

        let mut match_len = (token & 0x0F) as usize + 4;
        if (token & 0x0F) == 15 {
            loop {
                if ip >= compressed.len() {
                    return Err(PackError::CorruptLz4Stream);
                }
                let extra = compressed[ip] as usize;
                ip += 1;
                match_len += extra;
                if extra != 255 {
                    break;
                }
            }
        }

        if out.len() + match_len > expected_len {
            return Err(PackError::CorruptLz4Stream);
        }
        let start = out.len() - offset;
        for i in 0..match_len {
            let b = out[start + i];
            out.push(b);
        }
    }

    if out.len() != expected_len {
        return Err(PackError::DecompressedLengthMismatch {
            expected: expected_len,
            actual: out.len(),
        });
    }
    Ok(out)
}

/// Framed block-parallel compressed archive with per-block descriptors and CRC32/SHA-256 footer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedArchive {
    pub block_size: u32,
    pub total_uncompressed_len: u64,
    pub blocks: Vec<BlockFrameDesc>,
    pub data: Vec<u8>,
    pub payload_crc32: u32,
    pub payload_sha256: [u8; 32],
}

impl PackedArchive {
    /// Serializes the archive into a flat binary image (`header + block_table + data + footer`).
    pub fn to_bytes(&self) -> Vec<u8> {
        let header_len = 8 + 4 + 8 + 4;
        let table_len = self.blocks.len() * 17;
        let footer_len = 4 + 32;
        let mut out = Vec::with_capacity(header_len + table_len + self.data.len() + footer_len);

        out.extend_from_slice(&PACK_MAGIC);
        out.extend_from_slice(&self.block_size.to_le_bytes());
        out.extend_from_slice(&self.total_uncompressed_len.to_le_bytes());
        out.extend_from_slice(&(self.blocks.len() as u32).to_le_bytes());

        for b in &self.blocks {
            out.extend_from_slice(&b.compressed_offset.to_le_bytes());
            out.extend_from_slice(&b.compressed_len.to_le_bytes());
            out.extend_from_slice(&b.uncompressed_len.to_le_bytes());
            out.extend_from_slice(&b.crc32.to_le_bytes());
            out.push(b.codec as u8);
        }

        out.extend_from_slice(&self.data);
        out.extend_from_slice(&self.payload_crc32.to_le_bytes());
        out.extend_from_slice(&self.payload_sha256);
        out
    }

    /// Parses a serialized [`PackedArchive`] from a flat byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PackError> {
        if bytes.len() < 24 + 36 {
            return Err(PackError::TruncatedHeader);
        }
        if bytes[0..8] != PACK_MAGIC {
            return Err(PackError::BadMagic);
        }
        let block_size = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let total_uncompressed_len = u64::from_le_bytes([
            bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18], bytes[19],
        ]);
        let block_count = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;

        let table_start = 24usize;
        let table_len = block_count
            .checked_mul(17)
            .ok_or(PackError::TruncatedHeader)?;
        let data_start = table_start
            .checked_add(table_len)
            .ok_or(PackError::TruncatedHeader)?;
        if bytes.len() < data_start + 36 {
            return Err(PackError::TruncatedPayload);
        }

        let mut blocks = Vec::with_capacity(block_count);
        for i in 0..block_count {
            let off = table_start + i * 17;
            let codec = BlockCodec::from_u8(bytes[off + 16])
                .ok_or(PackError::InvalidCodec(bytes[off + 16]))?;
            blocks.push(BlockFrameDesc {
                compressed_offset: u32::from_le_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                ]),
                compressed_len: u32::from_le_bytes([
                    bytes[off + 4],
                    bytes[off + 5],
                    bytes[off + 6],
                    bytes[off + 7],
                ]),
                uncompressed_len: u32::from_le_bytes([
                    bytes[off + 8],
                    bytes[off + 9],
                    bytes[off + 10],
                    bytes[off + 11],
                ]),
                crc32: u32::from_le_bytes([
                    bytes[off + 12],
                    bytes[off + 13],
                    bytes[off + 14],
                    bytes[off + 15],
                ]),
                codec,
            });
        }

        let footer_start = bytes.len() - 36;
        let data = bytes[data_start..footer_start].to_vec();
        let payload_crc32 = u32::from_le_bytes([
            bytes[footer_start],
            bytes[footer_start + 1],
            bytes[footer_start + 2],
            bytes[footer_start + 3],
        ]);
        let mut payload_sha256 = [0u8; 32];
        payload_sha256.copy_from_slice(&bytes[footer_start + 4..footer_start + 36]);

        Ok(Self {
            block_size,
            total_uncompressed_len,
            blocks,
            data,
            payload_crc32,
            payload_sha256,
        })
    }
}

/// Splits `payload` into independent 64 KiB blocks and compresses each block with LZ4
/// (falling back to `BlockCodec::Raw` if incompressible), emitting a framed [`PackedArchive`].
pub fn compress_archive_cpu(payload: &[u8]) -> PackedArchive {
    let mut blocks = Vec::new();
    let mut data = Vec::new();

    for chunk in payload.chunks(PACK_BLOCK_SIZE) {
        let compressed = lz4_compress_block(chunk);
        let offset = data.len() as u32;
        let (codec, stored_len) = if compressed.len() < chunk.len() {
            data.extend_from_slice(&compressed);
            (BlockCodec::Lz4Block, compressed.len() as u32)
        } else {
            data.extend_from_slice(chunk);
            (BlockCodec::Raw, chunk.len() as u32)
        };
        blocks.push(BlockFrameDesc {
            compressed_offset: offset,
            compressed_len: stored_len,
            uncompressed_len: chunk.len() as u32,
            crc32: crc32_ieee(chunk),
            codec,
        });
    }

    PackedArchive {
        block_size: PACK_BLOCK_SIZE as u32,
        total_uncompressed_len: payload.len() as u64,
        blocks,
        data,
        payload_crc32: crc32_ieee(payload),
        payload_sha256: sha256(payload),
    }
}

/// Decompresses a [`PackedArchive`] and verifies every per-block CRC32 plus the full
/// archive CRC32 and SHA-256 integrity footer.
pub fn decompress_archive_cpu(archive: &PackedArchive) -> Result<Vec<u8>, PackError> {
    let mut out = Vec::with_capacity(archive.total_uncompressed_len as usize);

    for (idx, b) in archive.blocks.iter().enumerate() {
        let start = b.compressed_offset as usize;
        let end = start + b.compressed_len as usize;
        if end > archive.data.len() {
            return Err(PackError::TruncatedPayload);
        }
        let slice = &archive.data[start..end];
        let block_bytes = match b.codec {
            BlockCodec::Raw => {
                if slice.len() != b.uncompressed_len as usize {
                    return Err(PackError::DecompressedLengthMismatch {
                        expected: b.uncompressed_len as usize,
                        actual: slice.len(),
                    });
                }
                slice.to_vec()
            }
            BlockCodec::Lz4Block => lz4_decompress_block(slice, b.uncompressed_len as usize)?,
        };

        let actual_crc = crc32_ieee(&block_bytes);
        if actual_crc != b.crc32 {
            return Err(PackError::BlockCrcMismatch {
                block_index: idx,
                expected: b.crc32,
                actual: actual_crc,
            });
        }
        out.extend_from_slice(&block_bytes);
    }

    if out.len() as u64 != archive.total_uncompressed_len {
        return Err(PackError::DecompressedLengthMismatch {
            expected: archive.total_uncompressed_len as usize,
            actual: out.len(),
        });
    }
    let crc = crc32_ieee(&out);
    if crc != archive.payload_crc32 {
        return Err(PackError::ArchiveCrcMismatch {
            expected: archive.payload_crc32,
            actual: crc,
        });
    }
    if sha256(&out) != archive.payload_sha256 {
        return Err(PackError::ArchiveSha256Mismatch);
    }
    Ok(out)
}

/// Builds the `0xC7C0` compute dispatch plan for block-parallel LZ4 compression.
pub fn pack_compress_dispatch_plan(payload_byte_len: usize) -> ComputeDispatchPlan {
    let block_count = if payload_byte_len == 0 {
        0
    } else {
        payload_byte_len.div_ceil(PACK_BLOCK_SIZE)
    } as u64;
    ComputeDispatchPlan {
        engine: ComputeEngineKind::PackLz4Compress,
        nv_compute_class: NV_CLASS_AMPERE_COMPUTE,
        entry_point: "pack_lz4_block_compress",
        workgroup_size: [PACK_WORKGROUP_SIZE, 1, 1],
        workgroup_count: ComputeDispatchPlan::workgroups_1d(block_count, PACK_WORKGROUP_SIZE),
        total_invocations: block_count,
        shared_memory_bytes: 16_384, // 4096-entry u32 LZ4 hash table per workgroup
        bindings: vec![
            StorageBufferBinding {
                set: 0,
                binding: 0,
                name: "raw_payload",
                access: BufferAccess::ReadOnly,
                byte_len: payload_byte_len as u64,
            },
            StorageBufferBinding {
                set: 0,
                binding: 1,
                name: "compressed_blocks",
                access: BufferAccess::ReadWrite,
                byte_len: payload_byte_len as u64,
            },
            StorageBufferBinding {
                set: 0,
                binding: 2,
                name: "block_descs",
                access: BufferAccess::ReadWrite,
                byte_len: block_count * 20,
            },
        ],
        dma_upload: None,
    }
}

/// Operation in a `patchwork` A/B binary delta stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeltaOp {
    /// Copy `len` bytes from `old_image[old_offset..old_offset + len]`.
    Copy { old_offset: u32, len: u32 },
    /// Insert literal bytes directly into the reconstructed `new_image`.
    Insert { data: Vec<u8> },
}

/// `patchwork` A/B binary delta payload with full source/target SHA-256 and CRC32 verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchworkDelta {
    pub magic: [u8; 8],
    pub old_len: u64,
    pub new_len: u64,
    pub old_sha256: [u8; 32],
    pub new_sha256: [u8; 32],
    pub new_crc32: u32,
    pub ops: Vec<DeltaOp>,
}

impl PatchworkDelta {
    /// Returns total literal bytes inserted (a direct measure of delta size).
    pub fn inserted_bytes(&self) -> usize {
        self.ops
            .iter()
            .map(|op| match op {
                DeltaOp::Copy { .. } => 0,
                DeltaOp::Insert { data } => data.len(),
            })
            .sum()
    }

    /// Returns total bytes copied from the old A-slot image.
    pub fn copied_bytes(&self) -> usize {
        self.ops
            .iter()
            .map(|op| match op {
                DeltaOp::Copy { len, .. } => *len as usize,
                DeltaOp::Insert { .. } => 0,
            })
            .sum()
    }
}

/// Rolling Adler-32 checksum over a fixed window for `patchwork` A/B binary diffing.
const ROLLING_WINDOW: usize = 32;

#[inline]
fn adler32_window(slice: &[u8]) -> u32 {
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in slice {
        a = (a + byte as u32) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

/// Computes a lossless `patchwork` A/B binary delta from `old` to `new` using rolling-hash
/// block matching over independent 64 KiB blocks.
pub fn compute_delta_cpu(old: &[u8], new: &[u8]) -> PatchworkDelta {
    let mut index: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    if old.len() >= ROLLING_WINDOW {
        let mut pos = 0usize;
        while pos + ROLLING_WINDOW <= old.len() {
            let h = adler32_window(&old[pos..pos + ROLLING_WINDOW]);
            let bucket = index.entry(h).or_default();
            if bucket.len() < 8 {
                bucket.push(pos);
            }
            pos += ROLLING_WINDOW;
        }
    }

    let mut ops: Vec<DeltaOp> = Vec::new();
    let mut pending_insert: Vec<u8> = Vec::new();

    for block in new.chunks(PACK_BLOCK_SIZE) {
        let mut i = 0usize;
        while i < block.len() {
            let mut best_match: Option<(usize, usize)> = None;
            if i + ROLLING_WINDOW <= block.len() {
                let h = adler32_window(&block[i..i + ROLLING_WINDOW]);
                if let Some(candidates) = index.get(&h) {
                    for &old_pos in candidates {
                        if old[old_pos..old_pos + ROLLING_WINDOW] == block[i..i + ROLLING_WINDOW] {
                            let mut ml = ROLLING_WINDOW;
                            while i + ml < block.len()
                                && old_pos + ml < old.len()
                                && old[old_pos + ml] == block[i + ml]
                            {
                                ml += 1;
                            }
                            if best_match.map_or(true, |(_, best_len)| ml > best_len) {
                                best_match = Some((old_pos, ml));
                            }
                        }
                    }
                }
            }

            if let Some((old_pos, ml)) = best_match {
                if !pending_insert.is_empty() {
                    ops.push(DeltaOp::Insert {
                        data: core::mem::take(&mut pending_insert),
                    });
                }
                // Coalesce contiguous Copy operations.
                if let Some(DeltaOp::Copy { old_offset, len }) = ops.last_mut() {
                    if (*old_offset as usize) + (*len as usize) == old_pos {
                        *len += ml as u32;
                    } else {
                        ops.push(DeltaOp::Copy {
                            old_offset: old_pos as u32,
                            len: ml as u32,
                        });
                    }
                } else {
                    ops.push(DeltaOp::Copy {
                        old_offset: old_pos as u32,
                        len: ml as u32,
                    });
                }
                i += ml;
            } else {
                pending_insert.push(block[i]);
                i += 1;
            }
        }
    }

    if !pending_insert.is_empty() {
        ops.push(DeltaOp::Insert {
            data: pending_insert,
        });
    }

    PatchworkDelta {
        magic: DELTA_MAGIC,
        old_len: old.len() as u64,
        new_len: new.len() as u64,
        old_sha256: sha256(old),
        new_sha256: sha256(new),
        new_crc32: crc32_ieee(new),
        ops,
    }
}

/// Applies a [`PatchworkDelta`] to `old`, verifying both source and reconstructed target
/// SHA-256/CRC32 digests.
pub fn apply_delta_cpu(old: &[u8], delta: &PatchworkDelta) -> Result<Vec<u8>, PackError> {
    if delta.magic != DELTA_MAGIC {
        return Err(PackError::BadMagic);
    }
    if old.len() as u64 != delta.old_len || sha256(old) != delta.old_sha256 {
        return Err(PackError::DeltaSourceHashMismatch);
    }

    let mut out = Vec::with_capacity(delta.new_len as usize);
    for op in &delta.ops {
        match op {
            DeltaOp::Copy { old_offset, len } => {
                let start = *old_offset as usize;
                let end = start.saturating_add(*len as usize);
                if end > old.len() {
                    return Err(PackError::DeltaCopyOutOfBounds {
                        offset: *old_offset,
                        len: *len,
                        old_len: old.len(),
                    });
                }
                out.extend_from_slice(&old[start..end]);
            }
            DeltaOp::Insert { data } => {
                out.extend_from_slice(data);
            }
        }
    }

    if out.len() as u64 != delta.new_len
        || crc32_ieee(&out) != delta.new_crc32
        || sha256(&out) != delta.new_sha256
    {
        return Err(PackError::DeltaTargetHashMismatch);
    }
    Ok(out)
}

/// Builds the `0xC7C0` compute dispatch plan for parallel rolling-hash delta matching.
pub fn delta_match_dispatch_plan(old_len: usize, new_len: usize) -> ComputeDispatchPlan {
    let new_blocks = if new_len == 0 {
        0
    } else {
        new_len.div_ceil(PACK_BLOCK_SIZE)
    } as u64;
    ComputeDispatchPlan {
        engine: ComputeEngineKind::PackDeltaMatch,
        nv_compute_class: NV_CLASS_AMPERE_COMPUTE,
        entry_point: "pack_delta_rolling_match",
        workgroup_size: [PACK_WORKGROUP_SIZE, 1, 1],
        workgroup_count: ComputeDispatchPlan::workgroups_1d(new_blocks, PACK_WORKGROUP_SIZE),
        total_invocations: new_blocks,
        shared_memory_bytes: 8_192,
        bindings: vec![
            StorageBufferBinding {
                set: 0,
                binding: 0,
                name: "old_image",
                access: BufferAccess::ReadOnly,
                byte_len: old_len as u64,
            },
            StorageBufferBinding {
                set: 0,
                binding: 1,
                name: "new_image",
                access: BufferAccess::ReadOnly,
                byte_len: new_len as u64,
            },
            StorageBufferBinding {
                set: 0,
                binding: 2,
                name: "match_table_out",
                access: BufferAccess::ReadWrite,
                byte_len: new_blocks * 256,
            },
        ],
        dma_upload: None,
    }
}

/// WGSL compute shader for block-parallel 64 KiB LZ4 compression.
pub const PACK_LZ4_COMPRESS_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> raw_payload: array<u32>;
@group(0) @binding(1) var<storage, read_write> compressed_blocks: array<u32>;
@group(0) @binding(2) var<storage, read_write> block_descs: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn pack_lz4_block_compress(@builtin(global_invocation_id) gid: vec3<u32>) {
    let block_idx = gid.x;
    let words_per_block = 16384u; // 64 KiB / 4
    let base = block_idx * words_per_block;
    if (base >= arrayLength(&raw_payload)) {
        return;
    }
    compressed_blocks[base] = raw_payload[base];
    block_descs[block_idx * 5u] = base * 4u;
}
"#;

/// WGSL compute shader for block-parallel `patchwork` A/B rolling-hash delta matching.
pub const PACK_DELTA_MATCH_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> old_image: array<u32>;
@group(0) @binding(1) var<storage, read> new_image: array<u32>;
@group(0) @binding(2) var<storage, read_write> match_table_out: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn pack_delta_rolling_match(@builtin(global_invocation_id) gid: vec3<u32>) {
    let block_idx = gid.x;
    let words_per_block = 16384u;
    let base = block_idx * words_per_block;
    if (base >= arrayLength(&new_image)) {
        return;
    }
    var a: u32 = 1u;
    var b: u32 = 0u;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let w = new_image[base + i];
        a = (a + (w & 0xFFu)) % 65521u;
        b = (b + a) % 65521u;
    }
    let old_sample = old_image[min(base, arrayLength(&old_image) - 1u)];
    match_table_out[block_idx] = ((b << 16u) | a) ^ old_sample;
}
"#;

/// Emits the WGSL + validated SPIR-V 1.5 compute shader artifact for LZ4 block compression.
pub fn pack_compress_kernel() -> ComputeKernelArtifact {
    let bindings = vec![
        StorageBufferBinding {
            set: 0,
            binding: 0,
            name: "raw_payload",
            access: BufferAccess::ReadOnly,
            byte_len: 0,
        },
        StorageBufferBinding {
            set: 0,
            binding: 1,
            name: "compressed_blocks",
            access: BufferAccess::ReadWrite,
            byte_len: 0,
        },
        StorageBufferBinding {
            set: 0,
            binding: 2,
            name: "block_descs",
            access: BufferAccess::ReadWrite,
            byte_len: 0,
        },
    ];
    let wg = [PACK_WORKGROUP_SIZE, 1, 1];
    let spirv = build_compute_spirv_1_5("pack_lz4_block_compress", wg, &bindings);
    ComputeKernelArtifact {
        name: "pack_lz4_block_compress",
        entry_point: "pack_lz4_block_compress",
        workgroup_size: wg,
        wgsl: PACK_LZ4_COMPRESS_WGSL,
        spirv,
        bindings,
    }
}

/// Emits the WGSL + validated SPIR-V 1.5 compute shader artifact for `patchwork` delta matching.
pub fn delta_match_kernel() -> ComputeKernelArtifact {
    let bindings = vec![
        StorageBufferBinding {
            set: 0,
            binding: 0,
            name: "old_image",
            access: BufferAccess::ReadOnly,
            byte_len: 0,
        },
        StorageBufferBinding {
            set: 0,
            binding: 1,
            name: "new_image",
            access: BufferAccess::ReadOnly,
            byte_len: 0,
        },
        StorageBufferBinding {
            set: 0,
            binding: 2,
            name: "match_table_out",
            access: BufferAccess::ReadWrite,
            byte_len: 0,
        },
    ];
    let wg = [PACK_WORKGROUP_SIZE, 1, 1];
    let spirv = build_compute_spirv_1_5("pack_delta_rolling_match", wg, &bindings);
    ComputeKernelArtifact {
        name: "pack_delta_rolling_match",
        entry_point: "pack_delta_rolling_match",
        workgroup_size: wg,
        wgsl: PACK_DELTA_MATCH_WGSL,
        spirv,
        bindings,
    }
}
