// SPDX-License-Identifier: GPL-3.0-only
//! Pre-install font & bundle validator for Filigree.
//!
//! Validates raw `.ttf`, `.otf`, `.ttc`/`.otc`, and `.zip` bundles in memory
//! before any bytes are written to disk.

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use sex_archive::{no_progress, Archive, EntryKind, Format, IoError, Sink};
use sex_font::{font_collection_count, FontMetadata};
use sha2::{Digest, Sha256};
use ttf_parser::Face;

use crate::fast_ops::{ends_with_ignore_ascii_case, inspect_face_fast, HEX_LOWER};

/// Default per-member decompression cap (64 MiB) to guard against malformed archives.
pub const DEFAULT_MAX_ARCHIVE_MEMBER_BYTES: u64 = 64 * 1024 * 1024;
/// Default cumulative decompressed byte cap across all font members in a bundle (256 MiB).
pub const DEFAULT_MAX_BUNDLE_TOTAL_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum number of font faces accepted in a single `.ttc`/`.otc` collection.
pub const MAX_COLLECTION_FACES: u32 = 1024;
/// Maximum number of SFNT tables accepted in a single face directory.
pub const MAX_SFNT_TABLES: usize = 512;
/// Maximum number of font assets accepted from a single `.zip` bundle.
pub const MAX_BUNDLE_FONTS: usize = 512;
/// Upper bound for eager per-member `Vec::with_capacity` preallocation (64 KiB).
const MAX_MEMBER_PREALLOC_BYTES: usize = 64 * 1024;

/// Recognized container / font file formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputFormat {
    Ttf,
    Otf,
    Ttc,
    Otc,
    Zip,
}

impl InputFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            InputFormat::Ttf => "ttf",
            InputFormat::Otf => "otf",
            InputFormat::Ttc => "ttc",
            InputFormat::Otc => "otc",
            InputFormat::Zip => "zip",
        }
    }
}

/// Errors emitted by pre-install validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValidationError {
    EmptyInput,
    UnrecognizedFormat,
    EmptyCollection,
    TruncatedTable { face_index: u32, tag: [u8; 4] },
    CorruptFont { face_index: u32, reason: String },
    ZeroGlyphFace { face_index: u32 },
    UnsafeArchivePath(String),
    ArchiveError(String),
    NoFontsInArchive,
    OversizedMember { path: String, size: u64 },
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ValidationError::EmptyInput => f.write_str("empty input"),
            ValidationError::UnrecognizedFormat => f.write_str("unrecognized font or archive format"),
            ValidationError::EmptyCollection => f.write_str("font collection contains zero faces"),
            ValidationError::TruncatedTable { face_index, tag } => {
                let tag_str = core::str::from_utf8(tag).unwrap_or("????");
                write!(f, "face {face_index}: truncated SFNT table '{tag_str}'")
            }
            ValidationError::CorruptFont { face_index, reason } => {
                write!(f, "face {face_index}: corrupt font ({reason})")
            }
            ValidationError::ZeroGlyphFace { face_index } => {
                write!(f, "face {face_index}: font has zero glyphs")
            }
            ValidationError::UnsafeArchivePath(path) => {
                write!(f, "unsafe archive path rejected: {path}")
            }
            ValidationError::ArchiveError(msg) => write!(f, "archive error: {msg}"),
            ValidationError::NoFontsInArchive => f.write_str("archive contains no valid font files"),
            ValidationError::OversizedMember { path, size } => {
                write!(f, "archive member '{path}' exceeds size limit ({size} bytes)")
            }
        }
    }
}

/// Validated metadata for a single face within a font file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidatedFace {
    pub face_index: u32,
    pub metadata: FontMetadata,
}

/// Structured pre-install preview card returned before any file is written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstallPreview {
    pub source_name: String,
    pub format: InputFormat,
    pub sha256: [u8; 32],
    pub sha256_hex: String,
    pub byte_len: usize,
    pub faces: Vec<ValidatedFace>,
}

/// A validated font file (raw or extracted from a bundle) ready to install.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidatedFontAsset {
    pub preview: InstallPreview,
    pub bytes: Vec<u8>,
}

/// Compute raw SHA-256 digest.
pub fn sha256_digest(bytes: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Compute lowercase hexadecimal SHA-256 digest.
pub fn sha256_hex(bytes: &[u8]) -> String {
    encode_hex(&sha256_digest(bytes))
}

pub(crate) fn encode_hex(bytes: &[u8; 32]) -> String {
    let mut buf = [0u8; 64];
    for (i, &b) in bytes.iter().enumerate() {
        buf[i * 2] = HEX_LOWER[(b >> 4) as usize];
        buf[i * 2 + 1] = HEX_LOWER[(b & 0x0f) as usize];
    }
    String::from_utf8(buf.to_vec()).unwrap_or_default()
}

/// Validate raw `.ttf`, `.otf`, `.ttc`, or `.otc` bytes without touching the filesystem.
pub fn validate_font_bytes(bytes: &[u8], source_name: &str) -> Result<InstallPreview, ValidationError> {
    if bytes.is_empty() {
        return Err(ValidationError::EmptyInput);
    }
    let magic = bytes.get(..4).ok_or(ValidationError::UnrecognizedFormat)?;

    let (format, face_offsets) = if magic == b"ttcf" {
        let ttc_header = bytes.get(..12).ok_or(ValidationError::TruncatedTable {
            face_index: 0,
            tag: *b"ttcf",
        })?;
        let major_version = u16::from_be_bytes([ttc_header[4], ttc_header[5]]);
        if major_version != 1 && major_version != 2 {
            return Err(ValidationError::CorruptFont {
                face_index: 0,
                reason: format!("unsupported TTC major version {major_version}"),
            });
        }
        let num_fonts = font_collection_count(bytes).ok_or(ValidationError::CorruptFont {
            face_index: 0,
            reason: String::from("invalid TTC header"),
        })?;
        if num_fonts == 0 {
            return Err(ValidationError::EmptyCollection);
        }
        // Check against remaining bytes via division before any multiplication or allocation.
        let max_possible_faces = bytes.len().saturating_sub(12) / 4;
        if (num_fonts as usize) > max_possible_faces {
            return Err(ValidationError::TruncatedTable {
                face_index: 0,
                tag: *b"ttcf",
            });
        }
        if num_fonts > MAX_COLLECTION_FACES {
            return Err(ValidationError::CorruptFont {
                face_index: 0,
                reason: format!(
                    "TTC face count {num_fonts} exceeds maximum {MAX_COLLECTION_FACES}"
                ),
            });
        }
        let face_count = (num_fonts as usize)
            .min(MAX_COLLECTION_FACES as usize)
            .min(max_possible_faces);
        let offset_table_bytes =
            face_count
                .checked_mul(4)
                .ok_or(ValidationError::TruncatedTable {
                    face_index: 0,
                    tag: *b"ttcf",
                })?;
        let header_end =
            12usize
                .checked_add(offset_table_bytes)
                .ok_or(ValidationError::TruncatedTable {
                    face_index: 0,
                    tag: *b"ttcf",
                })?;
        let offset_table = bytes
            .get(12..header_end)
            .ok_or(ValidationError::TruncatedTable {
                face_index: 0,
                tag: *b"ttcf",
            })?;

        let mut offsets = Vec::with_capacity(face_count);
        let mut prev_off: Option<usize> = None;
        let mut seen_offsets: Option<BTreeSet<usize>> = None;
        for (idx, chunk) in offset_table.chunks_exact(4).enumerate() {
            let off = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
            if off < header_end {
                return Err(ValidationError::CorruptFont {
                    face_index: idx as u32,
                    reason: String::from("TTC face offset overlaps collection header"),
                });
            }
            if let Some(ref mut set) = seen_offsets {
                if !set.insert(off) {
                    return Err(ValidationError::CorruptFont {
                        face_index: idx as u32,
                        reason: String::from("duplicate TTC face offset"),
                    });
                }
            } else if let Some(prev) = prev_off {
                if off == prev {
                    return Err(ValidationError::CorruptFont {
                        face_index: idx as u32,
                        reason: String::from("duplicate TTC face offset"),
                    });
                } else if off < prev {
                    let mut set: BTreeSet<usize> = offsets.iter().copied().collect();
                    if !set.insert(off) {
                        return Err(ValidationError::CorruptFont {
                            face_index: idx as u32,
                            reason: String::from("duplicate TTC face offset"),
                        });
                    }
                    seen_offsets = Some(set);
                } else {
                    prev_off = Some(off);
                }
            } else {
                prev_off = Some(off);
            }
            offsets.push(off);
        }
        let first_magic = offsets[0]
            .checked_add(4)
            .and_then(|end| bytes.get(offsets[0]..end));
        let fmt = if first_magic == Some(b"OTTO") {
            InputFormat::Otc
        } else {
            InputFormat::Ttc
        };
        (fmt, offsets)
    } else if magic == [0x00, 0x01, 0x00, 0x00] || magic == b"true" || magic == b"typ1" {
        (InputFormat::Ttf, alloc::vec![0usize])
    } else if magic == b"OTTO" {
        (InputFormat::Otf, alloc::vec![0usize])
    } else {
        return Err(ValidationError::UnrecognizedFormat);
    };

    let mut faces = Vec::with_capacity(face_offsets.len());
    for (idx_usize, &sfnt_offset) in face_offsets.iter().enumerate() {
        let face_index = idx_usize as u32;
        validate_sfnt_directory(bytes, sfnt_offset, face_index)?;

        let face = Face::parse(bytes, face_index).map_err(|e| ValidationError::CorruptFont {
            face_index,
            reason: format!("{e:?}"),
        })?;

        if face.number_of_glyphs() == 0 {
            return Err(ValidationError::ZeroGlyphFace { face_index });
        }
        if face.units_per_em() == 0 {
            return Err(ValidationError::CorruptFont {
                face_index,
                reason: String::from("units_per_em is zero"),
            });
        }

        let metadata =
            inspect_face_fast(&face, face_index).ok_or_else(|| ValidationError::CorruptFont {
                face_index,
                reason: String::from("metadata inspection failed"),
            })?;

        faces.push(ValidatedFace {
            face_index,
            metadata,
        });
    }

    let sha256 = sha256_digest(bytes);
    let sha256_hex = encode_hex(&sha256);

    Ok(InstallPreview {
        source_name: String::from(source_name),
        format,
        sha256,
        sha256_hex,
        byte_len: bytes.len(),
        faces,
    })
}

fn validate_sfnt_directory(
    bytes: &[u8],
    sfnt_offset: usize,
    face_index: u32,
) -> Result<(), ValidationError> {
    let header_end = sfnt_offset
        .checked_add(12)
        .ok_or(ValidationError::TruncatedTable {
            face_index,
            tag: *b"sfnt",
        })?;
    let header = bytes
        .get(sfnt_offset..header_end)
        .ok_or(ValidationError::TruncatedTable {
            face_index,
            tag: *b"sfnt",
        })?;
    let sfnt_tag = &header[..4];
    let valid_sfnt = sfnt_tag == [0x00, 0x01, 0x00, 0x00]
        || sfnt_tag == b"OTTO"
        || sfnt_tag == b"true"
        || sfnt_tag == b"typ1";
    if !valid_sfnt {
        return Err(ValidationError::CorruptFont {
            face_index,
            reason: String::from("invalid SFNT signature"),
        });
    }

    let num_tables = u16::from_be_bytes([header[4], header[5]]) as usize;
    if num_tables == 0 {
        return Err(ValidationError::CorruptFont {
            face_index,
            reason: String::from("zero SFNT tables"),
        });
    }
    let max_possible_tables = bytes.len().saturating_sub(header_end) / 16;
    if num_tables > max_possible_tables {
        return Err(ValidationError::TruncatedTable {
            face_index,
            tag: *b"dir ",
        });
    }
    if num_tables > MAX_SFNT_TABLES {
        return Err(ValidationError::CorruptFont {
            face_index,
            reason: format!(
                "SFNT table count {num_tables} exceeds maximum {MAX_SFNT_TABLES}"
            ),
        });
    }
    let dir_bytes_len = num_tables
        .checked_mul(16)
        .ok_or(ValidationError::TruncatedTable {
            face_index,
            tag: *b"dir ",
        })?;
    let dir_end = header_end
        .checked_add(dir_bytes_len)
        .ok_or(ValidationError::TruncatedTable {
            face_index,
            tag: *b"dir ",
        })?;
    let dir_slice = bytes
        .get(header_end..dir_end)
        .ok_or(ValidationError::TruncatedTable {
            face_index,
            tag: *b"dir ",
        })?;

    // OpenType table directories are sorted by ascending tag; track strict monotonicity
    // in O(1) with zero allocations, falling back to a set only for unsorted fonts.
    let mut prev_tag: Option<u32> = None;
    let mut seen_tags: Option<BTreeSet<u32>> = None;
    for (rec_idx, rec) in dir_slice.chunks_exact(16).enumerate() {
        let tag = [rec[0], rec[1], rec[2], rec[3]];
        let tag_u32 = u32::from_be_bytes(tag);
        let dup = if let Some(ref mut set) = seen_tags {
            !set.insert(tag_u32)
        } else if let Some(prev) = prev_tag {
            if tag_u32 > prev {
                prev_tag = Some(tag_u32);
                false
            } else if tag_u32 == prev {
                true
            } else {
                let mut set = BTreeSet::new();
                for prior in dir_slice[..rec_idx * 16].chunks_exact(16) {
                    set.insert(u32::from_be_bytes([prior[0], prior[1], prior[2], prior[3]]));
                }
                let is_dup = !set.insert(tag_u32);
                seen_tags = Some(set);
                is_dup
            }
        } else {
            prev_tag = Some(tag_u32);
            false
        };
        if dup {
            let tag_str = core::str::from_utf8(&tag).unwrap_or("????");
            return Err(ValidationError::CorruptFont {
                face_index,
                reason: format!("duplicate SFNT table '{tag_str}'"),
            });
        }
        let offset_u32 = u32::from_be_bytes([rec[8], rec[9], rec[10], rec[11]]);
        let length_u32 = u32::from_be_bytes([rec[12], rec[13], rec[14], rec[15]]);

        // Guard both 32-bit SFNT offset space and host usize against wrap/overflow.
        offset_u32
            .checked_add(length_u32)
            .ok_or(ValidationError::TruncatedTable { face_index, tag })?;
        let offset = offset_u32 as usize;
        let length = length_u32 as usize;
        let end = offset
            .checked_add(length)
            .ok_or(ValidationError::TruncatedTable { face_index, tag })?;
        let table_bytes = bytes
            .get(offset..end)
            .ok_or(ValidationError::TruncatedTable { face_index, tag })?;

        if &tag == b"maxp" {
            if table_bytes.len() < 6 {
                return Err(ValidationError::TruncatedTable { face_index, tag });
            }
            let num_glyphs = u16::from_be_bytes([table_bytes[4], table_bytes[5]]);
            if num_glyphs == 0 {
                return Err(ValidationError::ZeroGlyphFace { face_index });
            }
        } else if &tag == b"head" {
            if table_bytes.len() < 54 {
                return Err(ValidationError::TruncatedTable { face_index, tag });
            }
        } else if &tag == b"name" {
            if table_bytes.len() < 6 {
                return Err(ValidationError::TruncatedTable { face_index, tag });
            }
            let count = u16::from_be_bytes([table_bytes[2], table_bytes[3]]) as usize;
            let storage_offset = u16::from_be_bytes([table_bytes[4], table_bytes[5]]) as usize;
            let records_bytes = count
                .checked_mul(12)
                .and_then(|n| n.checked_add(6))
                .ok_or(ValidationError::TruncatedTable { face_index, tag })?;
            if records_bytes > table_bytes.len() || storage_offset > table_bytes.len() {
                return Err(ValidationError::TruncatedTable { face_index, tag });
            }
        }
    }

    Ok(())
}

/// Sink that enforces an in-flight byte cap during archive decompression to stop zip bombs.
struct BoundedVecSink {
    buf: Vec<u8>,
    limit: u64,
    attempted_bytes: u64,
    overflowed: bool,
}

impl BoundedVecSink {
    fn new(hint_bytes: u64, limit: u64) -> Self {
        let cap = hint_bytes
            .min(limit)
            .min(MAX_MEMBER_PREALLOC_BYTES as u64) as usize;
        Self {
            buf: Vec::with_capacity(cap),
            limit,
            attempted_bytes: 0,
            overflowed: false,
        }
    }
}

impl Sink for BoundedVecSink {
    fn write_all(&mut self, data: &[u8]) -> core::result::Result<(), IoError> {
        let new_len = (self.buf.len() as u64).saturating_add(data.len() as u64);
        if new_len > self.limit {
            self.attempted_bytes = new_len;
            self.overflowed = true;
            return Err(IoError("archive member exceeds size limit"));
        }
        self.buf.extend_from_slice(data);
        Ok(())
    }
}

/// Validate and extract font files from a `.zip` bundle using `sex-archive`.
///
/// Rejects the entire bundle if any entry contains path traversal / unsafe paths
/// or if any included font file fails validation.
pub fn validate_bundle(
    zip_bytes: &[u8],
    _source_name: &str,
) -> Result<Vec<ValidatedFontAsset>, ValidationError> {
    validate_bundle_with_limit(zip_bytes, DEFAULT_MAX_ARCHIVE_MEMBER_BYTES)
}

/// Like [`validate_bundle`] with an explicit maximum decompressed member byte limit.
pub fn validate_bundle_with_limit(
    zip_bytes: &[u8],
    max_member_bytes: u64,
) -> Result<Vec<ValidatedFontAsset>, ValidationError> {
    if zip_bytes.is_empty() {
        return Err(ValidationError::EmptyInput);
    }
    let archive = Archive::open(zip_bytes)
        .map_err(|e| ValidationError::ArchiveError(format!("{e}")))?;

    if archive.format() != Format::Zip {
        return Err(ValidationError::UnrecognizedFormat);
    }

    // Pass 1: fail closed on ANY unsafe / path-traversal / link entry before reading payloads.
    for entry in archive.entries() {
        if !entry.safe
            || has_unsafe_path_syntax(&entry.raw_path)
            || has_unsafe_path_syntax(&entry.path)
            || matches!(entry.kind, EntryKind::Symlink | EntryKind::Hardlink)
        {
            return Err(ValidationError::UnsafeArchivePath(entry.raw_path.clone()));
        }
    }

    // Pass 2: extract & validate all font files in memory under strict per-member and cumulative caps.
    let max_total_bytes = DEFAULT_MAX_BUNDLE_TOTAL_BYTES.max(max_member_bytes);
    let mut total_extracted_bytes = 0u64;
    let mut assets = Vec::new();
    for (idx, entry) in archive.entries().iter().enumerate() {
        if entry.kind != EntryKind::File {
            continue;
        }
        if is_ignored_bundle_metadata(&entry.path) || !is_font_extension(&entry.path) {
            continue;
        }
        if assets.len() >= MAX_BUNDLE_FONTS {
            return Err(ValidationError::ArchiveError(format!(
                "archive exceeds maximum font asset count ({MAX_BUNDLE_FONTS})"
            )));
        }
        if entry.size > max_member_bytes {
            return Err(ValidationError::OversizedMember {
                path: entry.path.clone(),
                size: entry.size,
            });
        }
        let remaining_budget = max_total_bytes.saturating_sub(total_extracted_bytes);
        if entry.size > remaining_budget {
            return Err(ValidationError::OversizedMember {
                path: entry.path.clone(),
                size: total_extracted_bytes.saturating_add(entry.size),
            });
        }

        let effective_limit = max_member_bytes.min(remaining_budget);
        let mut sink = BoundedVecSink::new(entry.size, effective_limit);
        let extracted = match archive.extract(idx, &mut sink, &mut no_progress) {
            Ok(meta) => meta,
            Err(_) if sink.overflowed => {
                return Err(ValidationError::OversizedMember {
                    path: entry.path.clone(),
                    size: sink.attempted_bytes,
                });
            }
            Err(sex_archive::Error::UnsafePath(p)) => {
                return Err(ValidationError::UnsafeArchivePath(p));
            }
            Err(other) => return Err(ValidationError::ArchiveError(format!("{other}"))),
        };
        let buf = sink.buf;
        if (buf.len() as u64) > max_member_bytes {
            return Err(ValidationError::OversizedMember {
                path: extracted.path,
                size: buf.len() as u64,
            });
        }
        total_extracted_bytes = total_extracted_bytes.saturating_add(buf.len() as u64);

        let preview = validate_font_bytes(&buf, &extracted.path)?;
        assets.push(ValidatedFontAsset { preview, bytes: buf });
    }

    if assets.is_empty() {
        return Err(ValidationError::NoFontsInArchive);
    }
    Ok(assets)
}

/// Auto-detect `.zip` archive vs raw font file (`.ttf`, `.otf`, `.ttc`, `.otc`) and validate.
pub fn validate_input(
    bytes: &[u8],
    source_name: &str,
) -> Result<Vec<ValidatedFontAsset>, ValidationError> {
    if bytes.is_empty() {
        return Err(ValidationError::EmptyInput);
    }
    let looks_zip = bytes.starts_with(b"PK\x03\x04")
        || bytes.starts_with(b"PK\x05\x06")
        || bytes.starts_with(b"PK\x07\x08")
        || ends_with_ignore_ascii_case(source_name, ".zip");
    if looks_zip {
        validate_bundle(bytes, source_name)
    } else {
        let preview = validate_font_bytes(bytes, source_name)?;
        Ok(alloc::vec![ValidatedFontAsset {
            preview,
            bytes: bytes.to_vec(),
        }])
    }
}

fn has_unsafe_path_syntax(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    if bytes.is_empty() || bytes[0] == b'/' || bytes[0] == b'\\' {
        return true;
    }
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return true;
    }
    // Single byte scan for C0/DEL control chars, C1 control chars (>= 0x80 via char::is_control),
    // and `..` path traversal segments.
    let mut seg_start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x20 || b == 0x7f {
            return true;
        }
        if b >= 0x80 {
            if raw[i..].chars().any(char::is_control) {
                return true;
            }
            // No remaining control chars in `raw[i..]`; finish only segment check on rest.
            return raw[seg_start..].split(['/', '\\']).any(|seg| seg == "..");
        }
        if b == b'/' || b == b'\\' {
            if i - seg_start == 2 && bytes[seg_start] == b'.' && bytes[seg_start + 1] == b'.' {
                return true;
            }
            seg_start = i + 1;
        }
        i += 1;
    }
    bytes.len() - seg_start == 2 && bytes[seg_start] == b'.' && bytes[seg_start + 1] == b'.'
}

fn is_ignored_bundle_metadata(path: &str) -> bool {
    if path.starts_with("__MACOSX/") || path.starts_with("__MACOSX\\") || path == "__MACOSX" {
        return true;
    }
    let base = path.rsplit(['/', '\\']).next().unwrap_or(path);
    base.starts_with("._")
}

fn is_font_extension(path: &str) -> bool {
    ends_with_ignore_ascii_case(path, ".ttf")
        || ends_with_ignore_ascii_case(path, ".otf")
        || ends_with_ignore_ascii_case(path, ".ttc")
        || ends_with_ignore_ascii_case(path, ".otc")
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_archive::{ArchiveBuilder, OutputFormat};
    use sex_font::fallback::NOTO_CJK;
    use sex_font::{GEIST_MONO, GEIST_SANS};

    fn make_zip(items: &[(&str, &[u8])]) -> Vec<u8> {
        let mut builder = ArchiveBuilder::new(OutputFormat::Zip);
        for &(name, data) in items {
            builder
                .add_file(name, data.len() as u64, 0, data)
                .expect("add_file");
        }
        let mut out = Vec::new();
        builder.write(&mut out, &mut no_progress).expect("write zip");
        out
    }

    fn build_two_face_ttc(f1: &[u8], f2: &[u8]) -> Vec<u8> {
        let header_len = 20usize;
        let off1 = header_len;
        let off2 = header_len + f1.len();
        let mut out = Vec::with_capacity(off2 + f2.len());
        out.extend_from_slice(b"ttcf");
        out.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        out.extend_from_slice(&2u32.to_be_bytes());
        out.extend_from_slice(&(off1 as u32).to_be_bytes());
        out.extend_from_slice(&(off2 as u32).to_be_bytes());
        for (sfnt, delta) in [(f1, off1 as u32), (f2, off2 as u32)] {
            let start = out.len();
            out.extend_from_slice(sfnt);
            let num_tables = u16::from_be_bytes([sfnt[4], sfnt[5]]) as usize;
            for i in 0..num_tables {
                let rec = start + 12 + i * 16;
                let old = u32::from_be_bytes([
                    out[rec + 8],
                    out[rec + 9],
                    out[rec + 10],
                    out[rec + 11],
                ]);
                out[rec + 8..rec + 12].copy_from_slice(&(old + delta).to_be_bytes());
            }
        }
        out
    }

    #[test]
    fn validates_ttf_and_otf_with_sha256_preview() {
        let ttf = validate_font_bytes(GEIST_SANS, "Geist-Regular.ttf").expect("TTF valid");
        assert_eq!(ttf.format, InputFormat::Ttf);
        assert_eq!(ttf.faces.len(), 1);
        assert_eq!(ttf.sha256_hex.len(), 64);
        assert_eq!(ttf.sha256, sha256_digest(GEIST_SANS));

        let otf = validate_font_bytes(NOTO_CJK, "NotoSansCJK.otf").expect("OTF valid");
        assert_eq!(otf.format, InputFormat::Otf);
        assert_eq!(otf.faces.len(), 1);
    }

    #[test]
    fn validates_ttc_collection_preview() {
        let ttc = build_two_face_ttc(GEIST_SANS, GEIST_MONO);
        let preview = validate_font_bytes(&ttc, "Geist.ttc").expect("TTC valid");
        assert_eq!(preview.format, InputFormat::Ttc);
        assert_eq!(preview.faces.len(), 2);
        assert!(!preview.faces[0].metadata.is_monospace);
        assert!(preview.faces[1].metadata.is_monospace);
    }

    #[test]
    fn rejects_truncated_sfnt_table() {
        let truncated = &GEIST_SANS[..256];
        let err = validate_font_bytes(truncated, "broken.ttf").unwrap_err();
        assert!(matches!(err, ValidationError::TruncatedTable { .. }));
    }

    #[test]
    fn rejects_zero_glyph_face() {
        let mut patched = GEIST_SANS.to_vec();
        let num_tables = u16::from_be_bytes([patched[4], patched[5]]) as usize;
        for i in 0..num_tables {
            let rec = 12 + i * 16;
            if &patched[rec..rec + 4] == b"maxp" {
                let off = u32::from_be_bytes([
                    patched[rec + 8],
                    patched[rec + 9],
                    patched[rec + 10],
                    patched[rec + 11],
                ]) as usize;
                patched[off + 4..off + 6].copy_from_slice(&0u16.to_be_bytes());
                break;
            }
        }
        let err = validate_font_bytes(&patched, "zero.ttf").unwrap_err();
        assert_eq!(err, ValidationError::ZeroGlyphFace { face_index: 0 });
    }

    #[test]
    fn validates_and_extracts_zip_bundle() {
        let zip = make_zip(&[
            ("Geist/Geist-Regular.ttf", GEIST_SANS),
            ("Geist/GeistMono-Regular.ttf", GEIST_MONO),
            ("Geist/OFL.txt", b"SIL Open Font License"),
            ("__MACOSX/._Geist-Regular.ttf", b"not a font"),
        ]);
        let assets = validate_input(&zip, "Geist.zip").expect("zip bundle valid");
        assert_eq!(assets.len(), 2);
        assert_eq!(assets[0].preview.source_name, "Geist/Geist-Regular.ttf");
        assert_eq!(assets[1].preview.source_name, "Geist/GeistMono-Regular.ttf");
        assert_eq!(assets[0].bytes, GEIST_SANS);
    }

    #[test]
    fn rejects_zip_with_path_traversal() {
        let mut zip = make_zip(&[("aa/evil.ttf", GEIST_SANS)]);
        // Replace both local header and central directory occurrences of "aa/evil.ttf" with "../evil.ttf"
        let needle = b"aa/evil.ttf";
        let replacement = b"../evil.ttf";
        let mut replaced = 0usize;
        for i in 0..=zip.len().saturating_sub(needle.len()) {
            if &zip[i..i + needle.len()] == needle {
                zip[i..i + needle.len()].copy_from_slice(replacement);
                replaced += 1;
            }
        }
        assert_eq!(replaced, 2);
        let err = validate_bundle(&zip, "evil.zip").unwrap_err();
        assert!(matches!(err, ValidationError::UnsafeArchivePath(_)));
    }

    #[test]
    fn rejects_zip_with_corrupt_font_atomically() {
        let zip = make_zip(&[
            ("good.ttf", GEIST_SANS),
            ("corrupt.ttf", &GEIST_SANS[..128]),
        ]);
        let err = validate_bundle(&zip, "mixed.zip").unwrap_err();
        assert!(matches!(err, ValidationError::TruncatedTable { .. }));
    }

    #[test]
    fn rejects_16_byte_ttc_u32_max_oom_bomb() {
        // 16-byte TTC claiming u32::MAX faces (must reject before any allocation or overflow).
        let mut bomb = Vec::with_capacity(16);
        bomb.extend_from_slice(b"ttcf");
        bomb.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        bomb.extend_from_slice(&u32::MAX.to_be_bytes());
        bomb.extend_from_slice(&0u32.to_be_bytes());
        assert_eq!(bomb.len(), 16);

        let err = validate_font_bytes(&bomb, "oom-bomb.ttc").unwrap_err();
        assert_eq!(
            err,
            ValidationError::TruncatedTable {
                face_index: 0,
                tag: *b"ttcf",
            }
        );
    }

    #[test]
    fn rejects_ttc_exceeding_max_collection_faces_cap() {
        let count = MAX_COLLECTION_FACES + 1;
        let total = 12 + (count as usize) * 4;
        let mut crafted = alloc::vec![0u8; total];
        crafted[..4].copy_from_slice(b"ttcf");
        crafted[4..8].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        crafted[8..12].copy_from_slice(&count.to_be_bytes());

        let err = validate_font_bytes(&crafted, "too-many-faces.ttc").unwrap_err();
        assert!(matches!(
            err,
            ValidationError::CorruptFont { face_index: 0, .. }
        ));
    }

    #[test]
    fn rejects_ttc_duplicate_overlapping_and_overflowing_face_offsets() {
        // Duplicate face offset aliasing bomb (two faces pointing to the same valid SFNT).
        let mut dup = build_two_face_ttc(GEIST_SANS, GEIST_MONO);
        let first_off = [dup[12], dup[13], dup[14], dup[15]];
        dup[16..20].copy_from_slice(&first_off);
        let err = validate_font_bytes(&dup, "alias.ttc").unwrap_err();
        assert!(matches!(
            err,
            ValidationError::CorruptFont { face_index: 1, .. }
        ));

        // Offset overlapping the TTC header itself.
        let mut overlap = build_two_face_ttc(GEIST_SANS, GEIST_MONO);
        overlap[12..16].copy_from_slice(&4u32.to_be_bytes());
        let err = validate_font_bytes(&overlap, "overlap.ttc").unwrap_err();
        assert!(matches!(
            err,
            ValidationError::CorruptFont { face_index: 0, .. }
        ));

        // Offset = u32::MAX (must not panic on offsets[0] + 4).
        let mut max_off = Vec::new();
        max_off.extend_from_slice(b"ttcf");
        max_off.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        max_off.extend_from_slice(&1u32.to_be_bytes());
        max_off.extend_from_slice(&u32::MAX.to_be_bytes());
        let err = validate_font_bytes(&max_off, "max-offset.ttc").unwrap_err();
        assert_eq!(
            err,
            ValidationError::TruncatedTable {
                face_index: 0,
                tag: *b"sfnt",
            }
        );

        // Truncated 8-byte TTC header, zero-face TTC, and unsupported TTC major version.
        assert_eq!(
            validate_font_bytes(b"ttcf\x00\x01\x00\x00", "short.ttc").unwrap_err(),
            ValidationError::TruncatedTable {
                face_index: 0,
                tag: *b"ttcf",
            }
        );
        assert_eq!(
            validate_font_bytes(b"ttcf\x00\x01\x00\x00\x00\x00\x00\x00", "empty.ttc").unwrap_err(),
            ValidationError::EmptyCollection
        );
        assert!(matches!(
            validate_font_bytes(b"ttcf\x00\x63\x00\x00\x00\x00\x00\x01\x00\x00\x00\x10", "v99.ttc"),
            Err(ValidationError::CorruptFont { face_index: 0, .. })
        ));
    }

    #[test]
    fn rejects_overflowing_sfnt_table_offsets_and_excess_table_counts() {
        // SFNT table record with offset = u32::MAX, length = 16 (u32 overflow).
        let mut overflow = Vec::new();
        overflow.extend_from_slice(&[0x00, 0x01, 0x00, 0x00]); // TTF magic
        overflow.extend_from_slice(&1u16.to_be_bytes()); // numTables = 1
        overflow.extend_from_slice(&[0u8; 6]); // searchRange/entrySelector/rangeShift
        overflow.extend_from_slice(b"head");
        overflow.extend_from_slice(&0u32.to_be_bytes()); // checksum
        overflow.extend_from_slice(&u32::MAX.to_be_bytes()); // offset
        overflow.extend_from_slice(&16u32.to_be_bytes()); // length
        let err = validate_font_bytes(&overflow, "overflow.ttf").unwrap_err();
        assert_eq!(
            err,
            ValidationError::TruncatedTable {
                face_index: 0,
                tag: *b"head",
            }
        );

        // SFNT claiming u16::MAX tables in a tiny 16-byte buffer.
        let mut huge_dir = alloc::vec![0u8; 16];
        huge_dir[..4].copy_from_slice(&[0x00, 0x01, 0x00, 0x00]);
        huge_dir[4..6].copy_from_slice(&u16::MAX.to_be_bytes());
        assert_eq!(
            validate_font_bytes(&huge_dir, "huge-dir.ttf").unwrap_err(),
            ValidationError::TruncatedTable {
                face_index: 0,
                tag: *b"dir ",
            }
        );

        // SFNT exceeding MAX_SFNT_TABLES even when padded to full directory size.
        let excess = (MAX_SFNT_TABLES + 1) as u16;
        let mut padded_dir = alloc::vec![0u8; 12 + (excess as usize) * 16];
        padded_dir[..4].copy_from_slice(&[0x00, 0x01, 0x00, 0x00]);
        padded_dir[4..6].copy_from_slice(&excess.to_be_bytes());
        assert!(matches!(
            validate_font_bytes(&padded_dir, "excess-tables.ttf"),
            Err(ValidationError::CorruptFont { face_index: 0, .. })
        ));
    }

    #[test]
    fn rejects_duplicate_sfnt_tables_and_truncated_core_tables() {
        // Duplicate SFNT table tag (`head` listed twice).
        let mut dup = GEIST_SANS.to_vec();
        let num_tables = u16::from_be_bytes([dup[4], dup[5]]) as usize;
        assert!(num_tables >= 2);
        let first_tag = [dup[12], dup[13], dup[14], dup[15]];
        dup[28..32].copy_from_slice(&first_tag);
        let err = validate_font_bytes(&dup, "dup-tag.ttf").unwrap_err();
        assert!(matches!(
            err,
            ValidationError::CorruptFont { face_index: 0, .. }
        ));

        // Truncated maxp table (length = 4 < 6).
        let mut short_maxp = GEIST_SANS.to_vec();
        for i in 0..num_tables {
            let rec = 12 + i * 16;
            if &short_maxp[rec..rec + 4] == b"maxp" {
                short_maxp[rec + 12..rec + 16].copy_from_slice(&4u32.to_be_bytes());
                break;
            }
        }
        assert_eq!(
            validate_font_bytes(&short_maxp, "short-maxp.ttf").unwrap_err(),
            ValidationError::TruncatedTable {
                face_index: 0,
                tag: *b"maxp",
            }
        );

        // Truncated name table claiming more records than fit inside the table slice.
        let mut bad_name = GEIST_SANS.to_vec();
        for i in 0..num_tables {
            let rec = 12 + i * 16;
            if &bad_name[rec..rec + 4] == b"name" {
                let off = u32::from_be_bytes([
                    bad_name[rec + 8],
                    bad_name[rec + 9],
                    bad_name[rec + 10],
                    bad_name[rec + 11],
                ]) as usize;
                bad_name[off + 2..off + 4].copy_from_slice(&u16::MAX.to_be_bytes());
                break;
            }
        }
        assert_eq!(
            validate_font_bytes(&bad_name, "bad-name.ttf").unwrap_err(),
            ValidationError::TruncatedTable {
                face_index: 0,
                tag: *b"name",
            }
        );
    }

    #[test]
    fn enforces_in_flight_zip_size_cap_and_rejects_control_char_paths() {
        let zip = make_zip(&[("Geist-Regular.ttf", GEIST_SANS)]);
        let err = validate_bundle_with_limit(&zip, 1024).unwrap_err();
        assert!(matches!(err, ValidationError::OversizedMember { .. }));

        // Verify BoundedVecSink rejects overflow immediately during write_all without growing past limit.
        let mut sink = BoundedVecSink::new(1024, 16);
        assert!(sink.write_all(&[0u8; 12]).is_ok());
        assert!(sink.write_all(&[0u8; 8]).is_err());
        assert!(sink.overflowed);
        assert_eq!(sink.attempted_bytes, 20);
        assert_eq!(sink.buf.len(), 12);

        // Unsafe path syntax checks including control chars, drive prefixes, and Windows separators.
        assert!(has_unsafe_path_syntax("font\n.ttf"));
        assert!(has_unsafe_path_syntax("font\0.ttf"));
        assert!(has_unsafe_path_syntax("C:\\Fonts\\evil.ttf"));
        assert!(has_unsafe_path_syntax("dir\\..\\evil.ttf"));
        assert!(!has_unsafe_path_syntax("Geist/Geist-Regular.ttf"));
    }
}
