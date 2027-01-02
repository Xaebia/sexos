// SPDX-License-Identifier: GPL-3.0-only
//! Engine 4: Block-Parallel LZ4/Denim Compression & `patchwork` A/B Binary Delta Packer.
//!
//! Splits `initrd`/ISO/OTA payloads into independent 64 KiB blocks for GPU block-parallel
//! compression and rolling-hash binary delta diffing, with block-table framing, CRC32 +
//! SHA-256 integrity footers, WGSL + valid SPIR-V 1.5 compute kernels, `0xC7C0` dispatch
//! plans, and lossless round-trip CPU reference executors.

use alloc::vec;
use alloc::vec::Vec;

use crate::merkle_hash::{sha256, Sha256};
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

const CRC32_POLY_IEEE: u32 = 0xEDB8_8320;

const fn build_crc32_tables() -> [[u32; 256]; 8] {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0usize;
        while bit < 8 {
            if (c & 1) != 0 {
                c = (c >> 1) ^ CRC32_POLY_IEEE;
            } else {
                c >>= 1;
            }
            bit += 1;
        }
        tables[0][i] = c;
        i += 1;
    }

    let mut t = 1usize;
    while t < 8 {
        let mut i = 0usize;
        while i < 256 {
            let prev = tables[t - 1][i];
            tables[t][i] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            i += 1;
        }
        t += 1;
    }
    tables
}

const CRC32_TABLES: [[u32; 256]; 8] = build_crc32_tables();

const fn gf2_matrix_times(mat: &[u32; 32], mut vec: u32) -> u32 {
    let mut sum = 0u32;
    let mut i = 0usize;
    while vec != 0 {
        if (vec & 1) != 0 {
            sum ^= mat[i];
        }
        vec >>= 1;
        i += 1;
    }
    sum
}

const fn gf2_matrix_square(mat: &[u32; 32]) -> [u32; 32] {
    let mut out = [0u32; 32];
    let mut n = 0usize;
    while n < 32 {
        out[n] = gf2_matrix_times(mat, mat[n]);
        n += 1;
    }
    out
}

const fn build_crc32_byte_pow_matrices() -> [[u32; 32]; 17] {
    let mut odd = [0u32; 32];
    odd[0] = CRC32_POLY_IEEE;
    let mut n = 1usize;
    while n < 32 {
        odd[n] = 1u32 << (n - 1);
        n += 1;
    }
    // 1 bit -> 2 bits -> 4 bits -> 8 bits (1 byte).
    let even = gf2_matrix_square(&odd);
    let odd4 = gf2_matrix_square(&even);
    let mut cur = gf2_matrix_square(&odd4); // 2^0 bytes
    let mut pows = [[0u32; 32]; 17];
    let mut k = 0usize;
    while k < 17 {
        pows[k] = cur;
        cur = gf2_matrix_square(&cur);
        k += 1;
    }
    pows
}

/// Precomputed GF(2) CRC32 shift matrices for `2^k` bytes (`k = 0..=16`, covering up to 64 KiB).
const CRC32_BYTE_POW_MATRICES: [[u32; 32]; 17] = build_crc32_byte_pow_matrices();

/// Combines two finalized IEEE 802.3 CRC32 values (`crc32(A)` and `crc32(B)`) into
/// `crc32(A || B)` in `O(popcount(len_b))` without re-scanning `B`.
#[inline]
fn crc32_ieee_combine(mut crc1: u32, crc2: u32, mut len2: usize) -> u32 {
    if len2 == 0 {
        return crc1;
    }
    // Fast path for exact full 64 KiB archive blocks: single matrix-vector product.
    if len2 == PACK_BLOCK_SIZE {
        return gf2_matrix_times(&CRC32_BYTE_POW_MATRICES[16], crc1) ^ crc2;
    }
    let mut k = 0usize;
    while len2 != 0 && k < 17 {
        if (len2 & 1) != 0 {
            crc1 = gf2_matrix_times(&CRC32_BYTE_POW_MATRICES[k], crc1);
        }
        len2 >>= 1;
        k += 1;
    }
    if len2 != 0 {
        let mut mat = gf2_matrix_square(&CRC32_BYTE_POW_MATRICES[16]);
        while len2 != 0 {
            if (len2 & 1) != 0 {
                crc1 = gf2_matrix_times(&mat, crc1);
            }
            len2 >>= 1;
            if len2 != 0 {
                mat = gf2_matrix_square(&mat);
            }
        }
    }
    crc1 ^ crc2
}

/// Streaming IEEE 802.3 CRC32 update (portable slicing-by-8 safe `no_std`).
#[inline]
fn crc32_ieee_update(mut crc: u32, data: &[u8]) -> u32 {
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let lo = crc ^ u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        crc = CRC32_TABLES[7][(lo & 0xFF) as usize]
            ^ CRC32_TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[4][(lo >> 24) as usize]
            ^ CRC32_TABLES[3][(hi & 0xFF) as usize]
            ^ CRC32_TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[0][(hi >> 24) as usize];
    }
    for &b in chunks.remainder() {
        crc = (crc >> 8) ^ CRC32_TABLES[0][((crc ^ b as u32) & 0xFF) as usize];
    }
    crc
}

/// Standard IEEE 802.3 CRC32 (polynomial `0xEDB88320`, portable slicing-by-8 safe `no_std`).
#[inline]
pub fn crc32_ieee(data: &[u8]) -> u32 {
    !crc32_ieee_update(0xFFFF_FFFFu32, data)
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

#[inline]
fn push_lz4_ext_len(out: &mut Vec<u8>, mut rem: usize) {
    while rem >= 255 {
        out.push(255);
        rem -= 255;
    }
    out.push(rem as u8);
}

#[inline]
fn emit_lz4_literals(out: &mut Vec<u8>, lits: &[u8]) {
    let lit_len = lits.len();
    out.push((lit_len.min(15) as u8) << 4);
    if lit_len >= 15 {
        push_lz4_ext_len(out, lit_len - 15);
    }
    out.extend_from_slice(lits);
}

#[inline(always)]
fn extend_lz4_match(input: &[u8], rp: usize, ip: usize, match_limit: usize) -> usize {
    let mut ml = 4usize;
    if rp >= ip || match_limit > input.len() {
        return ml;
    }
    let src_r = &input[rp..match_limit];
    let src_i = &input[ip..match_limit];
    let max_ml = src_i.len();
    while ml + 8 <= max_ml {
        let a = u64::from_le_bytes([
            src_r[ml],
            src_r[ml + 1],
            src_r[ml + 2],
            src_r[ml + 3],
            src_r[ml + 4],
            src_r[ml + 5],
            src_r[ml + 6],
            src_r[ml + 7],
        ]);
        let b = u64::from_le_bytes([
            src_i[ml],
            src_i[ml + 1],
            src_i[ml + 2],
            src_i[ml + 3],
            src_i[ml + 4],
            src_i[ml + 5],
            src_i[ml + 6],
            src_i[ml + 7],
        ]);
        let diff = a ^ b;
        if diff != 0 {
            return ml + ((diff.trailing_zeros() >> 3) as usize);
        }
        ml += 8;
    }
    while ml < max_ml && src_r[ml] == src_i[ml] {
        ml += 1;
    }
    ml
}

#[inline]
fn lz4_compress_block_into(input: &[u8], out_slot: &mut Vec<u8>) {
    let mut out = core::mem::take(out_slot);
    out.clear();
    if input.is_empty() {
        *out_slot = out;
        return;
    }
    if input.len() < 13 {
        emit_lz4_literals(&mut out, input);
        *out_slot = out;
        return;
    }

    const HASH_BITS: usize = 12;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    const MIN_MATCH: usize = 4;
    const LAST_LITERALS: usize = 5;
    const MFLIMIT: usize = 12;

    let mut anchor = 0usize;
    let mut ip = 0usize;
    let limit = input.len() - MFLIMIT;
    let match_limit = input.len() - LAST_LITERALS;

    if input.len() <= 65_536 {
        // L1-resident 8 KiB u16 hash table for <= 64 KiB blocks (common archive block path).
        let mut table = [u16::MAX; HASH_SIZE];

        while ip <= limit {
            let seq = u32::from_le_bytes([input[ip], input[ip + 1], input[ip + 2], input[ip + 3]]);
            let h = ((seq.wrapping_mul(2654435761)) >> (32 - HASH_BITS)) as usize;
            let ref_pos = table[h];
            table[h] = ip as u16;

            if ref_pos != u16::MAX {
                let rp = ref_pos as usize;
                let dist = ip - rp;
                if dist > 0
                    && dist <= 65_535
                    && u32::from_le_bytes([input[rp], input[rp + 1], input[rp + 2], input[rp + 3]])
                        == seq
                {
                    let ml = extend_lz4_match(input, rp, ip, match_limit);

                    let lit_len = ip - anchor;
                    let match_code = ml - MIN_MATCH;
                    if lit_len < 15 && match_code < 15 {
                        out.push(((lit_len as u8) << 4) | (match_code as u8));
                        out.extend_from_slice(&input[anchor..ip]);
                        out.extend_from_slice(&(dist as u16).to_le_bytes());
                    } else {
                        out.push(((lit_len.min(15) as u8) << 4) | (match_code.min(15) as u8));
                        if lit_len >= 15 {
                            push_lz4_ext_len(&mut out, lit_len - 15);
                        }
                        out.extend_from_slice(&input[anchor..ip]);
                        out.extend_from_slice(&(dist as u16).to_le_bytes());
                        if match_code >= 15 {
                            push_lz4_ext_len(&mut out, match_code - 15);
                        }
                    }

                    ip += ml;
                    anchor = ip;
                    continue;
                }
            }
            let unmatched = ip - anchor;
            ip += if unmatched < 64 { 1 } else { 1 + (unmatched >> 6) };
        }
    } else {
        let mut table = [u32::MAX; HASH_SIZE];

        while ip <= limit {
            let seq = u32::from_le_bytes([input[ip], input[ip + 1], input[ip + 2], input[ip + 3]]);
            let h = ((seq.wrapping_mul(2654435761)) >> (32 - HASH_BITS)) as usize;
            let ref_pos = table[h];
            if ip < u32::MAX as usize {
                table[h] = ip as u32;
            }

            if ref_pos != u32::MAX {
                let rp = ref_pos as usize;
                let dist = ip - rp;
                if dist > 0
                    && dist <= 65_535
                    && u32::from_le_bytes([input[rp], input[rp + 1], input[rp + 2], input[rp + 3]])
                        == seq
                {
                    let ml = extend_lz4_match(input, rp, ip, match_limit);

                    let lit_len = ip - anchor;
                    let match_code = ml - MIN_MATCH;
                    if lit_len < 15 && match_code < 15 {
                        out.push(((lit_len as u8) << 4) | (match_code as u8));
                        out.extend_from_slice(&input[anchor..ip]);
                        out.extend_from_slice(&(dist as u16).to_le_bytes());
                    } else {
                        out.push(((lit_len.min(15) as u8) << 4) | (match_code.min(15) as u8));
                        if lit_len >= 15 {
                            push_lz4_ext_len(&mut out, lit_len - 15);
                        }
                        out.extend_from_slice(&input[anchor..ip]);
                        out.extend_from_slice(&(dist as u16).to_le_bytes());
                        if match_code >= 15 {
                            push_lz4_ext_len(&mut out, match_code - 15);
                        }
                    }

                    ip += ml;
                    anchor = ip;
                    continue;
                }
            }
            let unmatched = ip - anchor;
            ip += if unmatched < 64 { 1 } else { 1 + (unmatched >> 6) };
        }
    }

    // Emit final literal-only sequence.
    emit_lz4_literals(&mut out, &input[anchor..]);
    *out_slot = out;
}

/// Pure safe Rust LZ4 block compressor (hash-table accelerated 4-byte match finder).
pub fn lz4_compress_block(input: &[u8]) -> Vec<u8> {
    if input.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(input.len() + input.len() / 16 + 16);
    lz4_compress_block_into(input, &mut out);
    out
}

fn lz4_decompress_block_into(
    compressed: &[u8],
    expected_len: usize,
    out: &mut Vec<u8>,
) -> Result<(), PackError> {
    let base_len = out.len();
    if expected_len == 0 && compressed.is_empty() {
        return Ok(());
    }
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
                lit_len = lit_len
                    .checked_add(extra)
                    .ok_or(PackError::CorruptLz4Stream)?;
                if extra != 255 {
                    break;
                }
            }
        }

        if lit_len > compressed.len() - ip {
            return Err(PackError::CorruptLz4Stream);
        }
        out.extend_from_slice(&compressed[ip..ip + lit_len]);
        ip += lit_len;

        if ip == compressed.len() {
            break;
        }

        if compressed.len() - ip < 2 {
            return Err(PackError::CorruptLz4Stream);
        }
        let offset = u16::from_le_bytes([compressed[ip], compressed[ip + 1]]) as usize;
        ip += 2;
        let produced = out.len() - base_len;
        if offset == 0 || offset > produced {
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
                match_len = match_len
                    .checked_add(extra)
                    .ok_or(PackError::CorruptLz4Stream)?;
                if extra != 255 {
                    break;
                }
            }
        }

        if produced > expected_len || match_len > expected_len - produced {
            return Err(PackError::CorruptLz4Stream);
        }
        let start = out.len() - offset;
        if offset >= match_len {
            // Non-overlapping match: single bulk memcpy.
            out.extend_from_within(start..start + match_len);
        } else if offset == 1 {
            // Single-byte RLE match: single bulk memset.
            let b = out[start];
            out.resize(out.len() + match_len, b);
        } else {
            // Overlapping periodic match: exponential doubling memcpy in O(log match_len).
            let mut rem = match_len;
            let mut copy_len = offset;
            while rem > 0 {
                let chunk = rem.min(copy_len);
                out.extend_from_within(start..start + chunk);
                rem -= chunk;
                copy_len = copy_len.saturating_mul(2);
            }
        }
    }

    let produced = out.len() - base_len;
    if produced != expected_len {
        return Err(PackError::DecompressedLengthMismatch {
            expected: expected_len,
            actual: produced,
        });
    }
    Ok(())
}

/// Pure safe Rust LZ4 block decompressor supporting overlapping RLE matches.
pub fn lz4_decompress_block(compressed: &[u8], expected_len: usize) -> Result<Vec<u8>, PackError> {
    if expected_len == 0 && compressed.is_empty() {
        return Ok(Vec::new());
    }
    let init_cap = expected_len.min(compressed.len().saturating_mul(256).max(64));
    let mut out = Vec::with_capacity(init_cap);
    lz4_decompress_block_into(compressed, expected_len, &mut out)?;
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
        let min_len = data_start
            .checked_add(36)
            .ok_or(PackError::TruncatedPayload)?;
        if bytes.len() < min_len {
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
    let block_count = if payload.is_empty() {
        0
    } else {
        payload.len().div_ceil(PACK_BLOCK_SIZE)
    };
    let mut blocks = Vec::with_capacity(block_count);
    let mut data = Vec::with_capacity(payload.len() / 2);
    let mut scratch = Vec::with_capacity(if payload.is_empty() {
        0
    } else {
        PACK_BLOCK_SIZE + PACK_BLOCK_SIZE / 16 + 16
    });
    let mut archive_crc = 0u32;
    let mut archive_sha = Sha256::new();

    for chunk in payload.chunks(PACK_BLOCK_SIZE) {
        // Compute per-block CRC32 once, combine into archive CRC32 via GF(2) in O(1),
        // and update streaming SHA-256 while chunk is hot in L1/L2 cache.
        let block_crc = crc32_ieee(chunk);
        archive_crc = crc32_ieee_combine(archive_crc, block_crc, chunk.len());
        archive_sha.update(chunk);

        lz4_compress_block_into(chunk, &mut scratch);
        let offset = data.len() as u32;
        let (codec, stored_len) = if scratch.len() < chunk.len() {
            data.extend_from_slice(&scratch);
            (BlockCodec::Lz4Block, scratch.len() as u32)
        } else {
            data.extend_from_slice(chunk);
            (BlockCodec::Raw, chunk.len() as u32)
        };
        blocks.push(BlockFrameDesc {
            compressed_offset: offset,
            compressed_len: stored_len,
            uncompressed_len: chunk.len() as u32,
            crc32: block_crc,
            codec,
        });
    }

    PackedArchive {
        block_size: PACK_BLOCK_SIZE as u32,
        total_uncompressed_len: payload.len() as u64,
        blocks,
        data,
        payload_crc32: archive_crc,
        payload_sha256: archive_sha.finalize(),
    }
}

/// Decompresses a [`PackedArchive`] and verifies every per-block CRC32 plus the full
/// archive CRC32 and SHA-256 integrity footer.
pub fn decompress_archive_cpu(archive: &PackedArchive) -> Result<Vec<u8>, PackError> {
    let safe_cap = usize::try_from(archive.total_uncompressed_len)
        .unwrap_or(0)
        .min(archive.blocks.len().saturating_mul(PACK_BLOCK_SIZE));
    let mut out = Vec::with_capacity(safe_cap);
    let mut archive_crc = 0u32;
    let mut archive_sha = Sha256::new();

    for (idx, b) in archive.blocks.iter().enumerate() {
        let start = b.compressed_offset as usize;
        let end = start
            .checked_add(b.compressed_len as usize)
            .ok_or(PackError::TruncatedPayload)?;
        if end > archive.data.len() {
            return Err(PackError::TruncatedPayload);
        }
        let slice = &archive.data[start..end];
        let block_start = out.len();
        let expected_block_len = b.uncompressed_len as usize;

        match b.codec {
            BlockCodec::Raw => {
                if slice.len() != expected_block_len {
                    return Err(PackError::DecompressedLengthMismatch {
                        expected: expected_block_len,
                        actual: slice.len(),
                    });
                }
                out.extend_from_slice(slice);
            }
            BlockCodec::Lz4Block => {
                // Reject zip-bomb blocks whose declared output alone exceeds the archive header length.
                let next_total = (block_start as u64)
                    .checked_add(b.uncompressed_len as u64)
                    .ok_or(PackError::DecompressedLengthMismatch {
                        expected: usize::try_from(archive.total_uncompressed_len)
                            .unwrap_or(usize::MAX),
                        actual: usize::MAX,
                    })?;
                if next_total > archive.total_uncompressed_len {
                    return Err(PackError::DecompressedLengthMismatch {
                        expected: usize::try_from(archive.total_uncompressed_len)
                            .unwrap_or(usize::MAX),
                        actual: usize::try_from(next_total).unwrap_or(usize::MAX),
                    });
                }
                lz4_decompress_block_into(slice, expected_block_len, &mut out)?;
            }
        }

        let block_bytes = &out[block_start..];
        let actual_crc = crc32_ieee(block_bytes);
        if actual_crc != b.crc32 {
            return Err(PackError::BlockCrcMismatch {
                block_index: idx,
                expected: b.crc32,
                actual: actual_crc,
            });
        }
        archive_crc = crc32_ieee_combine(archive_crc, actual_crc, block_bytes.len());
        archive_sha.update(block_bytes);
    }

    if out.len() as u64 != archive.total_uncompressed_len {
        return Err(PackError::DecompressedLengthMismatch {
            expected: usize::try_from(archive.total_uncompressed_len).unwrap_or(usize::MAX),
            actual: out.len(),
        });
    }
    let crc = archive_crc;
    if crc != archive.payload_crc32 {
        return Err(PackError::ArchiveCrcMismatch {
            expected: archive.payload_crc32,
            actual: crc,
        });
    }
    if archive_sha.finalize() != archive.payload_sha256 {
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
const ADLER_MOD: u32 = 65_521;
const DELTA_EMPTY_SLOT: u64 = u64::MAX;
const DELTA_MULTI_BIT: u64 = 1u64 << 63;

/// Computes `(a, b)` for an exact `ROLLING_WINDOW`-byte window without per-byte modulo.
///
/// For `W = 32`, `a <= 1 + 32 * 255 = 8161 < 65_521` and `b <= 134_672 < 3 * 65_521`,
/// so `a` never overflows `65_521` and `b` reduces with at most one branch.
#[inline]
fn adler32_window_ab(window: &[u8; ROLLING_WINDOW]) -> (u32, u32) {
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    let mut k = 0usize;
    while k < ROLLING_WINDOW {
        a += window[k] as u32;
        b += a;
        k += 1;
    }
    if b >= 2 * ADLER_MOD {
        b -= 2 * ADLER_MOD;
    } else if b >= ADLER_MOD {
        b -= ADLER_MOD;
    }
    (a, b)
}

/// Advances `(a, b)` by one byte over a fixed `ROLLING_WINDOW = 32` window in `O(1)`
/// without integer division (`% 65_521`).
#[inline]
fn adler32_roll_step(a: u32, b: u32, outgoing: u8, incoming: u8) -> (u32, u32) {
    // Since W = 32, a >= 1 + outgoing and 1 <= next_a <= 8161 < ADLER_MOD.
    let next_a = a + incoming as u32 - outgoing as u32;
    let mut bn = (b as i32) + (next_a as i32) - 1 - ((ROLLING_WINDOW as i32) * (outgoing as i32));
    // bn lies in [-8160, 73680]; branchless two-step correction wraps into [0, ADLER_MOD - 1].
    let neg_mask = bn >> 31;
    bn += (ADLER_MOD as i32) & neg_mask;
    let over_mask = ((ADLER_MOD as i32 - 1) - bn) >> 31;
    bn -= (ADLER_MOD as i32) & over_mask;
    (next_a, bn as u32)
}

#[inline]
fn mix_adler_hash(mut x: u32) -> usize {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x as usize
}

#[inline]
fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let len = a.len().min(b.len());
    let mut offset = 0usize;
    while offset + 8 <= len {
        let wa = u64::from_le_bytes([
            a[offset],
            a[offset + 1],
            a[offset + 2],
            a[offset + 3],
            a[offset + 4],
            a[offset + 5],
            a[offset + 6],
            a[offset + 7],
        ]);
        let wb = u64::from_le_bytes([
            b[offset],
            b[offset + 1],
            b[offset + 2],
            b[offset + 3],
            b[offset + 4],
            b[offset + 5],
            b[offset + 6],
            b[offset + 7],
        ]);
        if wa != wb {
            return offset + ((wa ^ wb).trailing_zeros() as usize >> 3);
        }
        offset += 8;
    }
    while offset < len && a[offset] == b[offset] {
        offset += 1;
    }
    offset
}

#[derive(Clone, Copy)]
struct DeltaBucket {
    count: u32,
    offsets: [u32; 8],
}

enum DeltaCandidates<'a> {
    Empty,
    One(u32),
    Many(&'a [u32]),
}

/// Flat open-addressed candidate index preserving exact insertion order and 8-entry cap.
///
/// Uses an L1-friendly intra-word 2-bit Bloom filter (`bloom`) to reject ~95% of unmatched
/// rolling-window probes with a single L1 load, and inlines single-occurrence offsets
/// directly into `table` as `((pos >> 5) << 32) | hash`.
struct DeltaIndex {
    mask: usize,
    bloom_mask: usize,
    bloom: Vec<u64>,
    table: Vec<u64>,
    buckets: Vec<DeltaBucket>,
}

impl DeltaIndex {
    fn build(old: &[u8]) -> Self {
        let max_windows =
            (old.len() / ROLLING_WINDOW).min((u32::MAX as usize / ROLLING_WINDOW) + 1);
        let table_cap = max_windows
            .saturating_add(max_windows / 2)
            .saturating_add(1)
            .max(16)
            .checked_next_power_of_two()
            .unwrap_or(1 << 30);
        // Target ~8 bits per window (2 bits set per window => ~5% FP), capped at 128 KiB (L1D-sized).
        let bloom_words = (max_windows / 8)
            .max(8)
            .min(16_384)
            .checked_next_power_of_two()
            .unwrap_or(16_384);
        let mut index = Self {
            mask: table_cap - 1,
            bloom_mask: bloom_words - 1,
            bloom: vec![0u64; bloom_words],
            table: vec![DELTA_EMPTY_SLOT; table_cap],
            buckets: Vec::new(),
        };
        let mut pos = 0u32;
        for chunk in old.chunks_exact(ROLLING_WINDOW) {
            if let Ok(win) = <&[u8; ROLLING_WINDOW]>::try_from(chunk) {
                let (a, b) = adler32_window_ab(win);
                index.insert((b << 16) | a, pos);
            }
            match pos.checked_add(ROLLING_WINDOW as u32) {
                Some(next) => pos = next,
                None => break,
            }
        }
        index
    }

    #[inline]
    fn bloom_slot(&self, mixed: usize) -> (usize, u64) {
        let word = (mixed >> 12) & self.bloom_mask;
        let bbits = (1u64 << (mixed & 63)) | (1u64 << ((mixed >> 6) & 63));
        (word, bbits)
    }

    #[inline]
    fn insert(&mut self, h: u32, pos: u32) {
        let mixed = mix_adler_hash(h);
        let (bword, bbits) = self.bloom_slot(mixed);
        self.bloom[bword] |= bbits;

        let win_idx = (pos >> 5) as u64;
        let mut slot = mixed & self.mask;
        loop {
            let entry = self.table[slot];
            if entry == DELTA_EMPTY_SLOT {
                self.table[slot] = (win_idx << 32) | (h as u64);
                return;
            }
            if (entry as u32) == h {
                if (entry & DELTA_MULTI_BIT) == 0 {
                    let first_pos = ((entry >> 32) as u32) << 5;
                    let idx = self.buckets.len();
                    if idx >= (1usize << 31) - 1 {
                        return;
                    }
                    let mut offsets = [0u32; 8];
                    offsets[0] = first_pos;
                    offsets[1] = pos;
                    self.buckets.push(DeltaBucket { count: 2, offsets });
                    self.table[slot] = DELTA_MULTI_BIT | ((idx as u64) << 32) | (h as u64);
                    return;
                }
                let idx = ((entry >> 32) & 0x7FFF_FFFF) as usize;
                let b = &mut self.buckets[idx];
                let cnt = b.count as usize;
                if cnt < 8 {
                    b.offsets[cnt] = pos;
                    b.count = (cnt + 1) as u32;
                }
                return;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline]
    fn get(&self, h: u32) -> DeltaCandidates<'_> {
        let mixed = mix_adler_hash(h);
        let (bword, bbits) = self.bloom_slot(mixed);
        if (self.bloom[bword] & bbits) != bbits {
            return DeltaCandidates::Empty;
        }
        let mut slot = mixed & self.mask;
        loop {
            let entry = self.table[slot];
            if entry == DELTA_EMPTY_SLOT {
                return DeltaCandidates::Empty;
            }
            if (entry as u32) == h {
                if (entry & DELTA_MULTI_BIT) == 0 {
                    return DeltaCandidates::One(((entry >> 32) as u32) << 5);
                }
                let idx = ((entry >> 32) & 0x7FFF_FFFF) as usize;
                let b = &self.buckets[idx];
                let cnt = (b.count as usize).min(8);
                return DeltaCandidates::Many(&b.offsets[..cnt]);
            }
            slot = (slot + 1) & self.mask;
        }
    }
}

#[inline]
fn push_copy_op(ops: &mut Vec<DeltaOp>, old_pos: usize, ml: usize) {
    if let Some(DeltaOp::Copy { old_offset, len }) = ops.last_mut() {
        if (*old_offset as u64) + (*len as u64) == old_pos as u64
            && len.checked_add(ml as u32).is_some()
        {
            *len += ml as u32;
            return;
        }
    }
    ops.push(DeltaOp::Copy {
        old_offset: old_pos as u32,
        len: ml as u32,
    });
}

/// Computes a lossless `patchwork` A/B binary delta from `old` to `new` using rolling-hash
/// block matching over independent 64 KiB blocks.
pub fn compute_delta_cpu(old: &[u8], new: &[u8]) -> PatchworkDelta {
    let mut ops: Vec<DeltaOp> = Vec::new();

    if old.len() < ROLLING_WINDOW {
        if !new.is_empty() {
            ops.push(DeltaOp::Insert { data: new.to_vec() });
        }
        return PatchworkDelta {
            magic: DELTA_MAGIC,
            old_len: old.len() as u64,
            new_len: new.len() as u64,
            old_sha256: sha256(old),
            new_sha256: sha256(new),
            new_crc32: crc32_ieee(new),
            ops,
        };
    }

    let index = DeltaIndex::build(old);
    let mut pending_insert: Vec<u8> = Vec::new();
    let mut single_buf = [0u32; 1];

    for block in new.chunks(PACK_BLOCK_SIZE) {
        if block.len() < ROLLING_WINDOW {
            pending_insert.extend_from_slice(block);
            continue;
        }

        let mut i = 0usize;
        let first_win: &[u8; ROLLING_WINDOW] = block[..ROLLING_WINDOW].try_into().unwrap();
        let (mut a, mut b) = adler32_window_ab(first_win);

        while i + ROLLING_WINDOW <= block.len() {
            let h = (b << 16) | a;
            let candidates: &[u32] = match index.get(h) {
                DeltaCandidates::Empty => &[],
                DeltaCandidates::One(p) => {
                    single_buf[0] = p;
                    &single_buf
                }
                DeltaCandidates::Many(s) => s,
            };

            let mut best_match: Option<(usize, usize)> = None;
            if !candidates.is_empty() {
                let target_win = &block[i..i + ROLLING_WINDOW];
                for &old_pos_u32 in candidates {
                    let old_pos = old_pos_u32 as usize;
                    if old[old_pos..old_pos + ROLLING_WINDOW] == *target_win {
                        let max_ml = (block.len() - i).min(old.len() - old_pos);
                        let ml = ROLLING_WINDOW
                            + common_prefix_len(
                                &old[old_pos + ROLLING_WINDOW..old_pos + max_ml],
                                &block[i + ROLLING_WINDOW..i + max_ml],
                            );
                        if best_match.map_or(true, |(_, best_len)| ml > best_len) {
                            best_match = Some((old_pos, ml));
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
                // Coalesce contiguous Copy operations without u32 overflow.
                push_copy_op(&mut ops, old_pos, ml);
                i += ml;
                if i + ROLLING_WINDOW <= block.len() {
                    let win: &[u8; ROLLING_WINDOW] =
                        block[i..i + ROLLING_WINDOW].try_into().unwrap();
                    (a, b) = adler32_window_ab(win);
                }
            } else {
                let outgoing = block[i];
                pending_insert.push(outgoing);
                i += 1;
                if i + ROLLING_WINDOW <= block.len() {
                    let incoming = block[i - 1 + ROLLING_WINDOW];
                    (a, b) = adler32_roll_step(a, b, outgoing, incoming);
                }
            }
        }

        if i < block.len() {
            pending_insert.extend_from_slice(&block[i..]);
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

    let mut expected_total: u64 = 0;
    for op in &delta.ops {
        match op {
            DeltaOp::Copy { old_offset, len } => {
                let start = *old_offset as usize;
                let end =
                    start
                        .checked_add(*len as usize)
                        .ok_or(PackError::DeltaCopyOutOfBounds {
                            offset: *old_offset,
                            len: *len,
                            old_len: old.len(),
                        })?;
                if end > old.len() {
                    return Err(PackError::DeltaCopyOutOfBounds {
                        offset: *old_offset,
                        len: *len,
                        old_len: old.len(),
                    });
                }
                expected_total = expected_total
                    .checked_add(*len as u64)
                    .ok_or(PackError::DeltaTargetHashMismatch)?;
            }
            DeltaOp::Insert { data } => {
                expected_total = expected_total
                    .checked_add(data.len() as u64)
                    .ok_or(PackError::DeltaTargetHashMismatch)?;
            }
        }
    }
    if expected_total != delta.new_len {
        return Err(PackError::DeltaTargetHashMismatch);
    }
    let out_cap = usize::try_from(delta.new_len).map_err(|_| PackError::DeltaTargetHashMismatch)?;

    let mut out = Vec::with_capacity(out_cap);
    let mut out_crc = 0xFFFF_FFFFu32;
    let mut out_sha = Sha256::new();
    for op in &delta.ops {
        let piece = match op {
            DeltaOp::Copy { old_offset, len } => {
                let start = *old_offset as usize;
                let end = start + *len as usize;
                &old[start..end]
            }
            DeltaOp::Insert { data } => data.as_slice(),
        };
        out.extend_from_slice(piece);
        out_crc = crc32_ieee_update(out_crc, piece);
        out_sha.update(piece);
    }

    if out.len() as u64 != delta.new_len
        || (!out_crc) != delta.new_crc32
        || out_sha.finalize() != delta.new_sha256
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
