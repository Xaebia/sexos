// SPDX-License-Identifier: GPL-3.0-only
//! OOXML `.pptx` presentation importer and generator.
//!
//! Provides memory-bounded, panic-free parsing of OOXML `.pptx` presentations:
//! - [Content_Types].xml and presentation relationships
//! - Slide size <p:sldSz> and aspect ratio
//! - Palette color extraction from ppt/theme/theme1.xml
//! - Slide shapes <p:sp>, text hierarchy, bullets, typography <a:rPr>
//! - Vector shapes <a:prstGeom> (rect, roundRect, ellipse, line, arrow)
//! - Tables <p:graphicFrame> / <a:tbl>
//! - Embedded media pictures <p:pic> via slide rels
//! - Speaker notes <p:notes> from ppt/notesSlides/notesSlideN.xml
//! - Slide transitions <p:transition> (dissolve, push, wipe, zoom, fade)
//!
//! Also provides `export_pptx(&Deck) -> Result<Vec<u8>>` to serialize multi-slide
//! presentations with themes, transitions, shapes, tables, and speaker notes.

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;
use miniz_oxide::deflate::core::CompressorOxide;
use miniz_oxide::inflate::core::{decompress as tinfl_decompress, inflate_flags, DecompressorOxide};
use miniz_oxide::inflate::TINFLStatus;
use miniz_oxide::{DataFormat, MZError, MZFlush, MZStatus};
use sex_canvas::{Color, Rect};

use crate::deck::{AspectRatio, Deck, Slide};
use crate::elements::{
    FitMode, ImageElement, Paragraph, Shape, ShapeKind, SlideElement, StrokeStyle, TableCell,
    TableElement, TextAlign, TextBox, TextRun, Transition,
};
use crate::layout::SlideLayout;
use crate::{Error, Result};

/// Maximum allowed uncompressed size per archive member (32 MiB).
pub const MAX_ARCHIVE_MEMBER_BYTES: usize = 32 * 1024 * 1024;
/// Maximum cumulative extracted bytes per archive import (128 MiB).
pub const MAX_ARCHIVE_TOTAL_BYTES: usize = 128 * 1024 * 1024;
/// Maximum number of archive entries allowed to prevent zip DOS.
pub const MAX_ARCHIVE_ENTRIES: usize = 2048;
/// Maximum number of slides parsed per deck.
pub const MAX_SLIDES: usize = 500;

const XML_MAX_DEPTH: usize = 64;
const XML_MAX_NODES: usize = 50_000;

// ============================================================================
// Pure-Rust `#![no_std]` slice-by-4 IEEE 802.3 CRC32 (0xEDB88320)
// ============================================================================

const CRC32_TABLES: [[u32; 256]; 4] = {
    let mut tables = [[0u32; 256]; 4];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut b = 0;
        while b < 8 {
            c = if (c & 1) != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            b += 1;
        }
        tables[0][i] = c;
        i += 1;
    }
    let mut t = 1usize;
    while t < 4 {
        let mut j = 0usize;
        while j < 256 {
            let prev = tables[t - 1][j];
            tables[t][j] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            j += 1;
        }
        t += 1;
    }
    tables
};

#[inline]
pub(crate) fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    let mut chunks = bytes.chunks_exact(4);
    for c in chunks.by_ref() {
        let w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) ^ crc;
        crc = CRC32_TABLES[3][(w & 0xFF) as usize]
            ^ CRC32_TABLES[2][((w >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[1][((w >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[0][((w >> 24) & 0xFF) as usize];
    }
    for &b in chunks.remainder() {
        crc = (crc >> 8) ^ CRC32_TABLES[0][((crc ^ b as u32) & 0xFF) as usize];
    }
    !crc
}

// ============================================================================
// Fast in-memory ZIP reader (`ArchiveReader`) with reusable inflater + fallback
// ============================================================================

#[inline]
fn rd_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

#[inline]
fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

struct FastZipEntry<'a> {
    path: &'a str,
    local_offset: usize,
    method: u16,
    csize: usize,
    usize_: usize,
    crc: u32,
    is_dir: bool,
}

pub(crate) struct FastZip<'a> {
    bytes: &'a [u8],
    entries: Vec<FastZipEntry<'a>>,
    /// Entry indices sorted by `entries[i].path` for O(log E) exact lookup.
    sorted_idx: Vec<usize>,
    decompressor: Option<Box<DecompressorOxide>>,
    scratch: Vec<u8>,
}

impl<'a> FastZip<'a> {
    /// Attempt to parse `bytes` as a standard in-memory ZIP archive (STORE/DEFLATE,
    /// clean UTF-8 paths, non-Zip64, unencrypted). Returns `Ok(None)` when the archive
    /// uses exotic features (Zip64, Zstd/XZ/LZMA, CP437, backslashes, prefix shift)
    /// so the caller seamlessly falls back to `sex_archive::Archive`.
    fn try_open(bytes: &'a [u8]) -> Result<Option<Self>> {
        if bytes.len() < 22 {
            return Ok(None);
        }
        const EOCD_SIG: u32 = 0x0605_4b50;
        const CDH_SIG: u32 = 0x0201_4b50;

        let search_start = bytes.len().saturating_sub(22 + 65535);
        let mut eocd_pos = None;
        let mut i = bytes.len() - 22;
        loop {
            if rd_u32(bytes, i) == EOCD_SIG {
                let comment_len = rd_u16(bytes, i + 20) as usize;
                if i + 22 + comment_len == bytes.len() {
                    eocd_pos = Some(i);
                    break;
                }
            }
            if i == search_start {
                break;
            }
            i -= 1;
        }
        let Some(eocd) = eocd_pos else {
            return Ok(None);
        };

        let disk = rd_u16(bytes, eocd + 4);
        let cd_disk = rd_u16(bytes, eocd + 6);
        let count_disk = rd_u16(bytes, eocd + 8);
        let count = rd_u16(bytes, eocd + 10);
        let cd_size = rd_u32(bytes, eocd + 12) as usize;
        let cd_offset = rd_u32(bytes, eocd + 16) as usize;

        if disk != 0
            || cd_disk != 0
            || count != count_disk
            || count == 0xFFFF
            || cd_size == 0xFFFF_FFFF
            || cd_offset == 0xFFFF_FFFF
        {
            return Ok(None);
        }

        if (count as usize) > MAX_ARCHIVE_ENTRIES {
            return Err(Error::MalformedDocument);
        }

        let Some(cd_end) = cd_offset.checked_add(cd_size) else {
            return Ok(None);
        };
        if cd_end != eocd {
            // Prefix-shifted or Zip64 locator present -> let sex_archive handle it.
            return Ok(None);
        }

        let mut entries = Vec::with_capacity(count as usize);
        let mut pos = cd_offset;
        for _ in 0..count {
            if pos + 46 > cd_end || rd_u32(bytes, pos) != CDH_SIG {
                return Ok(None);
            }
            let made_by_os = bytes[pos + 5];
            let flags = rd_u16(bytes, pos + 8);
            let method = rd_u16(bytes, pos + 10);
            let crc = rd_u32(bytes, pos + 16);
            let csize_u32 = rd_u32(bytes, pos + 20);
            let usize_u32 = rd_u32(bytes, pos + 24);
            let name_len = rd_u16(bytes, pos + 28) as usize;
            let extra_len = rd_u16(bytes, pos + 30) as usize;
            let comment_len = rd_u16(bytes, pos + 32) as usize;
            let ext_attr = rd_u32(bytes, pos + 38);
            let local_u32 = rd_u32(bytes, pos + 42);

            if (flags & 1) != 0
                || (method != 0 && method != 8)
                || csize_u32 == 0xFFFF_FFFF
                || usize_u32 == 0xFFFF_FFFF
                || local_u32 == 0xFFFF_FFFF
            {
                return Ok(None);
            }

            let name_start = pos + 46;
            let extra_start = name_start + name_len;
            let comment_start = extra_start + extra_len;
            let next_pos = comment_start + comment_len;
            if next_pos > cd_end {
                return Ok(None);
            }

            // Bail to sex_archive if Zip64 (0x0001) or Info-ZIP Unicode Path (0x7075) extra present.
            if extra_len >= 4 {
                let extra = &bytes[extra_start..comment_start];
                let mut x = 0usize;
                while x + 4 <= extra.len() {
                    let id = rd_u16(extra, x);
                    let sz = rd_u16(extra, x + 2) as usize;
                    if id == 0x0001 || id == 0x7075 {
                        return Ok(None);
                    }
                    let Some(end) = (x + 4).checked_add(sz).filter(|&e| e <= extra.len()) else {
                        break;
                    };
                    x = end;
                }
            }

            let name_bytes = &bytes[name_start..extra_start];
            let Ok(raw_name) = core::str::from_utf8(name_bytes) else {
                return Ok(None);
            };
            // Require clean normalized paths on fast path; delegate backslashes / traversal / leading slash.
            if raw_name.is_empty()
                || raw_name.starts_with('/')
                || raw_name.starts_with("./")
                || raw_name.contains('\\')
                || raw_name.contains("//")
                || raw_name.contains("/./")
                || raw_name.contains("..")
            {
                return Ok(None);
            }

            let unix_mode = if made_by_os == 3 {
                Some(ext_attr >> 16)
            } else {
                None
            };
            let is_dir = raw_name.ends_with('/')
                || unix_mode.is_some_and(|m| m & 0o170000 == 0o040000)
                || (made_by_os == 0 && (ext_attr & 0x10) != 0);
            let is_link = unix_mode.is_some_and(|m| m & 0o170000 == 0o120000);
            if is_link {
                return Ok(None);
            }

            let path = raw_name.trim_end_matches('/');
            let local_offset = local_u32 as usize;
            if local_offset >= bytes.len() {
                return Ok(None);
            }

            if !(path.is_empty() && is_dir) {
                entries.push(FastZipEntry {
                    path,
                    local_offset,
                    method,
                    csize: csize_u32 as usize,
                    usize_: if is_dir { 0 } else { usize_u32 as usize },
                    crc,
                    is_dir,
                });
            }
            pos = next_pos;
        }

        if pos != cd_end {
            return Ok(None);
        }

        let mut sorted_idx: Vec<usize> = (0..entries.len()).collect();
        sorted_idx.sort_unstable_by(|&a, &b| entries[a].path.cmp(entries[b].path));

        Ok(Some(Self {
            bytes,
            entries,
            sorted_idx,
            decompressor: None,
            scratch: Vec::new(),
        }))
    }

    fn find(&self, target_path: &str) -> Option<usize> {
        let trimmed: Cow<'_, str> = if target_path.contains('\\') {
            Cow::Owned(target_path.replace('\\', "/"))
        } else {
            Cow::Borrowed(target_path)
        };
        let key = trimmed.trim_start_matches('/');
        if let Ok(pos) = self
            .sorted_idx
            .binary_search_by(|&idx| self.entries[idx].path.cmp(key))
        {
            return Some(self.sorted_idx[pos]);
        }
        // Case-insensitive fallback
        for (i, e) in self.entries.iter().enumerate() {
            if e.path.eq_ignore_ascii_case(key) {
                return Some(i);
            }
        }
        None
    }

    fn extract_by_index<'b>(
        &'b mut self,
        idx: usize,
        total_extracted: &mut usize,
    ) -> Option<&'b [u8]> {
        const LFH_SIG: u32 = 0x0403_4b50;
        let e = self.entries.get(idx)?;
        if e.is_dir {
            return None;
        }
        let usize_ = e.usize_;
        let csize = e.csize;
        let crc = e.crc;
        let method = e.method;
        let local_offset = e.local_offset;
        let expected_path = e.path;

        if usize_ > MAX_ARCHIVE_MEMBER_BYTES {
            return None;
        }
        let new_total = total_extracted.checked_add(usize_)?;
        if new_total > MAX_ARCHIVE_TOTAL_BYTES {
            return None;
        }

        if local_offset.checked_add(30)? > self.bytes.len() {
            return None;
        }
        if rd_u32(self.bytes, local_offset) != LFH_SIG {
            return None;
        }
        let lh_flags = rd_u16(self.bytes, local_offset + 6);
        if (lh_flags & 1) != 0 {
            return None;
        }
        if rd_u16(self.bytes, local_offset + 8) != method {
            return None;
        }
        if (lh_flags & 0x08) == 0 {
            let lh_crc = rd_u32(self.bytes, local_offset + 14);
            let lh_csize = rd_u32(self.bytes, local_offset + 18) as usize;
            let lh_usize = rd_u32(self.bytes, local_offset + 22) as usize;
            if lh_crc != crc || lh_csize != csize || lh_usize != usize_ {
                return None;
            }
        }

        let lh_name_len = rd_u16(self.bytes, local_offset + 26) as usize;
        let lh_extra_len = rd_u16(self.bytes, local_offset + 28) as usize;
        let name_start = local_offset + 30;
        let name_end = name_start.checked_add(lh_name_len)?;
        let data_start = name_end.checked_add(lh_extra_len)?;
        let data_end = data_start.checked_add(csize)?;
        if data_end > self.bytes.len() {
            return None;
        }

        let lh_name = &self.bytes[name_start..name_end];
        if lh_name != expected_path.as_bytes() {
            return None;
        }

        let raw = &self.bytes[data_start..data_end];
        if method == 0 {
            if csize != usize_ || crc32_ieee(raw) != crc {
                return None;
            }
            *total_extracted = new_total;
            return Some(raw);
        }

        // Method 8: DEFLATE via single reused DecompressorOxide directly into self.scratch
        if usize_ == 0 {
            // Still verify stream decodes to 0 bytes with valid CRC32 (0).
            if crc != 0 {
                return None;
            }
            let decomp = self
                .decompressor
                .get_or_insert_with(|| Box::new(DecompressorOxide::new()));
            decomp.init();
            let mut empty = [0u8; 1];
            let (status, _, out_n) = tinfl_decompress(
                decomp,
                raw,
                &mut empty,
                0,
                inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF,
            );
            if status != TINFLStatus::Done || out_n != 0 {
                return None;
            }
            return Some(&[]);
        }

        let decomp = self
            .decompressor
            .get_or_insert_with(|| Box::new(DecompressorOxide::new()));
        decomp.init();

        // Cap initial buffer growth against compressed size to avoid bomb pre-allocs.
        // Reuse existing scratch capacity without redundant zeroing (miniz_oxide only
        // reads backreferences from bytes already written before `out_pos`).
        let init_cap = csize.saturating_mul(8).max(4096).min(usize_);
        if self.scratch.len() < init_cap {
            self.scratch.resize(init_cap, 0);
        }

        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        let mut cur_len = init_cap;
        loop {
            let flags = inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF;
            let (status, consumed, written) = tinfl_decompress(
                decomp,
                &raw[in_pos..],
                &mut self.scratch[..cur_len],
                out_pos,
                flags,
            );
            in_pos += consumed;
            out_pos += written;
            match status {
                TINFLStatus::Done => break,
                TINFLStatus::HasMoreOutput => {
                    if out_pos >= usize_ {
                        return None;
                    }
                    let next_len = cur_len.saturating_mul(2).min(usize_);
                    if next_len <= cur_len {
                        return None;
                    }
                    cur_len = next_len;
                    if self.scratch.len() < cur_len {
                        self.scratch.resize(cur_len, 0);
                    }
                }
                _ => return None,
            }
        }

        if out_pos != usize_ {
            return None;
        }
        if crc32_ieee(&self.scratch[..out_pos]) != crc {
            return None;
        }
        *total_extracted = new_total;
        Some(&self.scratch[..out_pos])
    }
}

pub(crate) enum ArchiveReader<'a> {
    Fast(FastZip<'a>),
    Slow {
        archive: sex_archive::Archive<&'a [u8]>,
        scratch: Vec<u8>,
    },
}

impl<'a> ArchiveReader<'a> {
    pub(crate) fn open(bytes: &'a [u8]) -> Result<Self> {
        if let Some(fz) = FastZip::try_open(bytes)? {
            return Ok(Self::Fast(fz));
        }
        let archive = sex_archive::Archive::open(bytes).map_err(|_| Error::InvalidFormat)?;
        if archive.entries().len() > MAX_ARCHIVE_ENTRIES {
            return Err(Error::MalformedDocument);
        }
        Ok(Self::Slow {
            archive,
            scratch: Vec::new(),
        })
    }

    #[inline]
    pub(crate) fn entry_count(&self) -> usize {
        match self {
            Self::Fast(f) => f.entries.len(),
            Self::Slow { archive, .. } => archive.entries().len(),
        }
    }

    #[inline]
    pub(crate) fn entry_path(&self, idx: usize) -> &str {
        match self {
            Self::Fast(f) => f.entries[idx].path,
            Self::Slow { archive, .. } => archive.entries()[idx].path.as_str(),
        }
    }

    #[inline]
    pub(crate) fn entry_is_dir(&self, idx: usize) -> bool {
        match self {
            Self::Fast(f) => f.entries[idx].is_dir,
            Self::Slow { archive, .. } => archive.entries()[idx].is_dir(),
        }
    }

    pub(crate) fn find(&self, target_path: &str) -> Option<usize> {
        match self {
            Self::Fast(f) => f.find(target_path),
            Self::Slow { archive, .. } => {
                let clean: Cow<'_, str> = if target_path.contains('\\') {
                    Cow::Owned(target_path.replace('\\', "/"))
                } else {
                    Cow::Borrowed(target_path)
                };
                let trimmed = clean.trim_start_matches('/');
                if let Some(idx) = archive.find(trimmed) {
                    return Some(idx);
                }
                for (i, entry) in archive.entries().iter().enumerate() {
                    if entry.path.eq_ignore_ascii_case(trimmed) {
                        return Some(i);
                    }
                }
                None
            }
        }
    }

    pub(crate) fn extract_by_index_borrowed<'b>(
        &'b mut self,
        idx: usize,
        total_extracted: &mut usize,
    ) -> Option<&'b [u8]> {
        match self {
            Self::Fast(f) => f.extract_by_index(idx, total_extracted),
            Self::Slow { archive, scratch } => {
                let entry = archive.entries().get(idx)?;
                if entry.size_known && entry.size > MAX_ARCHIVE_MEMBER_BYTES as u64 {
                    return None;
                }
                scratch.clear();
                if entry.size_known {
                    let reserve = (entry.size as usize).min(1024 * 1024);
                    if scratch.capacity() < reserve {
                        scratch.reserve(reserve - scratch.capacity());
                    }
                }
                let mut sink = BoundedSink {
                    out: scratch,
                    member_limit: MAX_ARCHIVE_MEMBER_BYTES,
                    total_extracted,
                    total_limit: MAX_ARCHIVE_TOTAL_BYTES,
                };
                if archive
                    .extract(idx, &mut sink, &mut sex_archive::no_progress)
                    .is_ok()
                {
                    Some(scratch.as_slice())
                } else {
                    None
                }
            }
        }
    }

    pub(crate) fn extract_borrowed<'b>(
        &'b mut self,
        target_path: &str,
        total_extracted: &mut usize,
    ) -> Option<&'b [u8]> {
        let idx = self.find(target_path)?;
        self.extract_by_index_borrowed(idx, total_extracted)
    }

    pub(crate) fn extract_owned(
        &mut self,
        target_path: &str,
        total_extracted: &mut usize,
    ) -> Option<Vec<u8>> {
        self.extract_borrowed(target_path, total_extracted)
            .map(|b| b.to_vec())
    }

    pub(crate) fn extract_by_index_owned(
        &mut self,
        idx: usize,
        total_extracted: &mut usize,
    ) -> Option<Vec<u8>> {
        self.extract_by_index_borrowed(idx, total_extracted)
            .map(|b| b.to_vec())
    }
}

struct BoundedSink<'a> {
    out: &'a mut Vec<u8>,
    member_limit: usize,
    total_extracted: &'a mut usize,
    total_limit: usize,
}

impl<'a> sex_archive::Sink for BoundedSink<'a> {
    fn write_all(&mut self, data: &[u8]) -> core::result::Result<(), sex_archive::IoError> {
        let new_member = self.out.len().saturating_add(data.len());
        if new_member > self.member_limit {
            return Err(sex_archive::IoError("archive member exceeds 32 MiB limit"));
        }
        let new_total = (*self.total_extracted).saturating_add(data.len());
        if new_total > self.total_limit {
            return Err(sex_archive::IoError(
                "total archive extracted bytes exceed 128 MiB limit",
            ));
        }
        *self.total_extracted = new_total;
        self.out.extend_from_slice(data);
        Ok(())
    }
}

/// Extract entry bytes from a zip archive by path (normalizing separators) with defensive size bounds.
pub fn extract_archive_file(
    archive: &sex_archive::Archive<&[u8]>,
    target_path: &str,
    total_extracted: &mut usize,
) -> Option<Vec<u8>> {
    let clean: Cow<'_, str> = if target_path.contains('\\') {
        Cow::Owned(target_path.replace('\\', "/"))
    } else {
        Cow::Borrowed(target_path)
    };
    let trimmed = clean.trim_start_matches('/');

    let extract_idx = |idx: usize, total: &mut usize| -> Option<Vec<u8>> {
        let entry = archive.entries().get(idx)?;
        if entry.size_known && entry.size > MAX_ARCHIVE_MEMBER_BYTES as u64 {
            return None;
        }
        let cap = if entry.size_known {
            (entry.size as usize).min(1024 * 1024)
        } else {
            0
        };
        let mut out = Vec::with_capacity(cap);
        let mut sink = BoundedSink {
            out: &mut out,
            member_limit: MAX_ARCHIVE_MEMBER_BYTES,
            total_extracted: total,
            total_limit: MAX_ARCHIVE_TOTAL_BYTES,
        };
        if archive
            .extract(idx, &mut sink, &mut sex_archive::no_progress)
            .is_ok()
        {
            Some(out)
        } else {
            None
        }
    };

    if let Some(idx) = archive.find(trimmed) {
        if let Some(data) = extract_idx(idx, total_extracted) {
            return Some(data);
        }
    }
    for (i, entry) in archive.entries().iter().enumerate() {
        if entry.path.eq_ignore_ascii_case(trimmed) {
            if let Some(data) = extract_idx(i, total_extracted) {
                return Some(data);
            }
        }
    }
    None
}

// ============================================================================
// Zero-copy single-pass XML pull scanner (`XmlScanner`, shared with keynote.rs)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub(crate) enum XmlEvent<'a> {
    Start {
        name: &'a str,
        attrs_raw: &'a str,
        /// Depth of this element (root = 1).
        depth: usize,
        empty: bool,
    },
    End {
        /// Depth of the element that just closed (root = 1).
        depth: usize,
    },
    Text {
        raw: &'a str,
        depth: usize,
        is_cdata: bool,
    },
}

pub(crate) struct XmlScanner<'a> {
    xml: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
    node_count: usize,
    started_root: bool,
    finished_root: bool,
}

impl<'a> XmlScanner<'a> {
    pub(crate) fn new(xml: &'a str) -> Self {
        Self {
            xml,
            bytes: xml.as_bytes(),
            pos: 0,
            depth: 0,
            node_count: 0,
            started_root: false,
            finished_root: false,
        }
    }

    #[inline]
    fn slice(&self, start: usize, end: usize) -> core::result::Result<&'a str, ()> {
        if start <= end
            && end <= self.xml.len()
            && self.xml.is_char_boundary(start)
            && self.xml.is_char_boundary(end)
        {
            Ok(&self.xml[start..end])
        } else {
            Err(())
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        let bytes = self.bytes;
        let mut p = self.pos;
        while p < bytes.len() && matches!(bytes[p], b' ' | b'\t' | b'\r' | b'\n') {
            p += 1;
        }
        self.pos = p;
    }

    fn skip_until(&mut self, pat: &[u8]) -> core::result::Result<(), ()> {
        let len = pat.len();
        let bytes = self.bytes;
        if len == 0 {
            return Ok(());
        }
        let first = pat[0];
        let mut p = self.pos;
        let limit = bytes.len().saturating_sub(len);
        while p <= limit {
            if bytes[p] == first && &bytes[p..p + len] == pat {
                self.pos = p + len;
                return Ok(());
            }
            p += 1;
        }
        self.pos = bytes.len();
        Err(())
    }

    pub(crate) fn next_event(&mut self) -> core::result::Result<Option<XmlEvent<'a>>, ()> {
        if self.finished_root {
            return Ok(None);
        }

        if !self.started_root {
            self.skip_ws();
            loop {
                if self.pos >= self.bytes.len() {
                    return Err(());
                }
                let rem = &self.bytes[self.pos..];
                if rem.starts_with(b"<?") {
                    self.skip_until(b"?>")?;
                    self.skip_ws();
                } else if rem.starts_with(b"<!--") {
                    self.skip_until(b"-->")?;
                    self.skip_ws();
                } else if rem.starts_with(b"<!DOCTYPE") {
                    self.skip_until(b">")?;
                    self.skip_ws();
                } else {
                    break;
                }
            }
            if self.bytes.get(self.pos) != Some(&b'<') {
                return Err(());
            }
            self.started_root = true;
            return self.parse_start_tag();
        }

        loop {
            if self.pos >= self.bytes.len() {
                return if self.depth == 0 { Ok(None) } else { Err(()) };
            }

            if self.bytes[self.pos] != b'<' {
                let bytes = self.bytes;
                let text_start = self.pos;
                let mut p = text_start + 1;
                while p < bytes.len() && bytes[p] != b'<' {
                    p += 1;
                }
                self.pos = p;
                let raw = self.slice(text_start, p)?;
                return Ok(Some(XmlEvent::Text {
                    raw,
                    depth: self.depth,
                    is_cdata: false,
                }));
            }

            let rem = &self.bytes[self.pos..];
            if rem.starts_with(b"<!--") {
                self.skip_until(b"-->")?;
            } else if rem.starts_with(b"<![CDATA[") {
                self.pos += 9;
                let cdata_start = self.pos;
                self.skip_until(b"]]>")?;
                let cdata_end = self.pos - 3;
                let raw = self.slice(cdata_start, cdata_end)?;
                return Ok(Some(XmlEvent::Text {
                    raw,
                    depth: self.depth,
                    is_cdata: true,
                }));
            } else if rem.starts_with(b"<?") {
                self.skip_until(b"?>")?;
            } else if rem.starts_with(b"<!") {
                self.skip_until(b">")?;
            } else if rem.starts_with(b"</") {
                self.pos += 2;
                let close_start = self.pos;
                while self.pos < self.bytes.len() && self.bytes[self.pos] != b'>' {
                    self.pos += 1;
                }
                if self.pos >= self.bytes.len() {
                    return Err(());
                }
                let _ = self.slice(close_start, self.pos)?;
                self.pos += 1;
                let closed_depth = self.depth;
                self.depth = self.depth.saturating_sub(1);
                if self.depth == 0 {
                    self.finished_root = true;
                }
                return Ok(Some(XmlEvent::End {
                    depth: closed_depth,
                }));
            } else {
                return self.parse_start_tag();
            }
        }
    }

    fn parse_start_tag(&mut self) -> core::result::Result<Option<XmlEvent<'a>>, ()> {
        // `self.depth` is current nesting depth (0 for root); xml_utils checks `depth > 64`.
        if self.depth > XML_MAX_DEPTH {
            return Err(());
        }
        self.node_count += 1;
        if self.node_count > XML_MAX_NODES {
            return Err(());
        }

        if self.bytes.get(self.pos) != Some(&b'<') {
            return Err(());
        }
        let bytes = self.bytes;
        let mut p = self.pos + 1;

        let name_start = p;
        while p < bytes.len() {
            match bytes[p] {
                b' ' | b'\t' | b'\r' | b'\n' | b'/' | b'>' => break,
                _ => p += 1,
            }
        }
        let name = self.slice(name_start, p)?;
        if name.is_empty() {
            return Err(());
        }

        let attrs_start = p;
        let attrs_end;
        loop {
            while p < bytes.len() && matches!(bytes[p], b' ' | b'\t' | b'\r' | b'\n') {
                p += 1;
            }
            if p >= bytes.len() {
                return Err(());
            }
            let b = bytes[p];
            if b == b'>' || (b == b'/' && p + 1 < bytes.len() && bytes[p + 1] == b'>') {
                attrs_end = p;
                break;
            }
            // Validate attribute key
            let key_start = p;
            while p < bytes.len() {
                match bytes[p] {
                    b'=' | b' ' | b'\t' | b'\r' | b'\n' | b'/' | b'>' => break,
                    _ => p += 1,
                }
            }
            if key_start == p {
                return Err(());
            }
            let _ = self.slice(key_start, p)?;
            while p < bytes.len() && matches!(bytes[p], b' ' | b'\t' | b'\r' | b'\n') {
                p += 1;
            }
            if bytes.get(p) == Some(&b'=') {
                p += 1;
                while p < bytes.len() && matches!(bytes[p], b' ' | b'\t' | b'\r' | b'\n') {
                    p += 1;
                }
                let Some(&quote) = bytes.get(p) else {
                    return Err(());
                };
                if quote != b'"' && quote != b'\'' {
                    return Err(());
                }
                p += 1;
                let val_start = p;
                while p < bytes.len() && bytes[p] != quote {
                    p += 1;
                }
                if p >= bytes.len() {
                    return Err(());
                }
                let _ = self.slice(val_start, p)?;
                p += 1;
            }
        }
        self.pos = p;

        let attrs_raw = self.slice(attrs_start, attrs_end)?;
        let elem_depth = self.depth + 1;
        if self.pos + 1 < self.bytes.len()
            && self.bytes[self.pos] == b'/'
            && self.bytes[self.pos + 1] == b'>'
        {
            self.pos += 2;
            if self.depth == 0 {
                self.finished_root = true;
            }
            Ok(Some(XmlEvent::Start {
                name,
                attrs_raw,
                depth: elem_depth,
                empty: true,
            }))
        } else if self.bytes.get(self.pos) == Some(&b'>') {
            self.pos += 1;
            self.depth = elem_depth;
            Ok(Some(XmlEvent::Start {
                name,
                attrs_raw,
                depth: elem_depth,
                empty: false,
            }))
        } else {
            Err(())
        }
    }
}

#[inline]
pub(crate) fn xml_local_name(name: &str) -> &str {
    match name.as_bytes().iter().rposition(|&b| b == b':') {
        Some(pos) => &name[pos + 1..],
        None => name,
    }
}

#[inline]
fn next_attr<'a>(attrs: &'a str, pos: &mut usize) -> Option<(&'a str, &'a str)> {
    let b = attrs.as_bytes();
    while *pos < b.len() && matches!(b[*pos], b' ' | b'\t' | b'\r' | b'\n') {
        *pos += 1;
    }
    if *pos >= b.len() {
        return None;
    }
    let key_start = *pos;
    while *pos < b.len() && !matches!(b[*pos], b'=' | b' ' | b'\t' | b'\r' | b'\n') {
        *pos += 1;
    }
    let key = &attrs[key_start..*pos];
    while *pos < b.len() && matches!(b[*pos], b' ' | b'\t' | b'\r' | b'\n') {
        *pos += 1;
    }
    let mut val = "";
    if b.get(*pos) == Some(&b'=') {
        *pos += 1;
        while *pos < b.len() && matches!(b[*pos], b' ' | b'\t' | b'\r' | b'\n') {
            *pos += 1;
        }
        if let Some(&q) = b.get(*pos) {
            if q == b'"' || q == b'\'' {
                *pos += 1;
                let val_start = *pos;
                while *pos < b.len() && b[*pos] != q {
                    *pos += 1;
                }
                val = &attrs[val_start..*pos];
                if *pos < b.len() {
                    *pos += 1;
                }
            }
        }
    }
    Some((key, val))
}

/// Retrieve first attribute matching exact key or namespace-stripped local name (zero-alloc when unescaped).
#[inline]
pub(crate) fn xml_attr<'a>(attrs_raw: &'a str, target: &str) -> Option<Cow<'a, str>> {
    let mut pos = 0;
    while let Some((k, v)) = next_attr(attrs_raw, &mut pos) {
        if k == target || xml_local_name(k) == target {
            return Some(decode_entities_cow(v));
        }
    }
    None
}

/// Retrieve `r:id` (or `*:id` with len > 3) attribute on `<p:sldId>`.
#[inline]
fn xml_attr_prefixed_id<'a>(attrs_raw: &'a str) -> Option<Cow<'a, str>> {
    let mut pos = 0;
    while let Some((k, v)) = next_attr(attrs_raw, &mut pos) {
        if k == "r:id" || (k.ends_with(":id") && k.len() > 3) {
            return Some(decode_entities_cow(v));
        }
    }
    None
}

#[inline]
pub(crate) fn decode_entities_cow(input: &str) -> Cow<'_, str> {
    if !input.as_bytes().contains(&b'&') {
        return Cow::Borrowed(input);
    }
    let mut out = String::with_capacity(input.len());
    push_decoded_entities(&mut out, input);
    Cow::Owned(out)
}

pub(crate) fn push_decoded_entities(out: &mut String, input: &str) {
    if !input.as_bytes().contains(&b'&') {
        out.push_str(input);
        return;
    }
    let mut rest = input;
    while let Some(amp_idx) = rest.find('&') {
        out.push_str(&rest[..amp_idx]);
        let rem = &rest[amp_idx + 1..];
        if let Some(semi_idx) = rem.find(';') {
            let entity = &rem[..semi_idx];
            if semi_idx <= 12
                && !entity.contains('&')
                && !entity.contains('<')
                && !entity.contains(' ')
            {
                match entity {
                    "amp" => out.push('&'),
                    "lt" => out.push('<'),
                    "gt" => out.push('>'),
                    "quot" => out.push('"'),
                    "apos" => out.push('\''),
                    _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                        if let Ok(code) = u32::from_str_radix(&entity[2..], 16) {
                            out.push(core::char::from_u32(code).unwrap_or('\u{FFFD}'));
                        } else {
                            out.push('&');
                            out.push_str(entity);
                            out.push(';');
                        }
                    }
                    _ if entity.starts_with('#') => {
                        if let Ok(code) = entity[1..].parse::<u32>() {
                            out.push(core::char::from_u32(code).unwrap_or('\u{FFFD}'));
                        } else {
                            out.push('&');
                            out.push_str(entity);
                            out.push(';');
                        }
                    }
                    _ => {
                        out.push('&');
                        out.push_str(entity);
                        out.push(';');
                    }
                }
                rest = &rem[semi_idx + 1..];
                continue;
            }
        }
        out.push('&');
        rest = rem;
    }
    out.push_str(rest);
}

// ============================================================================
// Color & EMU helpers
// ============================================================================

#[inline(always)]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[inline(always)]
fn hex_byte(hi: u8, lo: u8) -> Option<u8> {
    Some((hex_nibble(hi)? << 4) | hex_nibble(lo)?)
}

/// Parse a hex color string like "FF0077" into Color safely without char-boundary slice panics.
#[inline]
pub fn parse_hex_color(hex: &str) -> Option<Color> {
    let b = hex.trim_start_matches('#').as_bytes();
    if b.len() == 6 {
        let r = hex_byte(b[0], b[1])?;
        let g = hex_byte(b[2], b[3])?;
        let bv = hex_byte(b[4], b[5])?;
        Some(Color::rgb(r, g, bv))
    } else if b.len() == 8 {
        let a = hex_byte(b[0], b[1])?;
        let r = hex_byte(b[2], b[3])?;
        let g = hex_byte(b[4], b[5])?;
        let bv = hex_byte(b[6], b[7])?;
        Some(Color::rgba(r, g, bv, a))
    } else {
        None
    }
}

/// Deck pixels per typographic point: the slide is emu_h / 12700 points tall.
#[inline]
fn px_per_pt(emu_h: f32, deck_h: f32) -> f32 {
    if emu_h.is_finite() && emu_h > 0.0 && deck_h.is_finite() && deck_h > 0.0 {
        deck_h / (emu_h / 12_700.0)
    } else {
        deck_h / 540.0
    }
}

#[inline]
fn emu_to_pixels(emu: f32, emu_total: f32, logical_total: f32) -> f32 {
    if !emu.is_finite() {
        return 0.0;
    }
    let res = if emu_total.is_finite()
        && emu_total > 0.0
        && logical_total.is_finite()
        && logical_total > 0.0
    {
        (emu / emu_total) * logical_total
    } else {
        emu / 9525.0
    };
    if res.is_finite() {
        res.clamp(-100_000.0, 100_000.0)
    } else {
        0.0
    }
}

// ============================================================================
// Single-pass PPTX Importer
// ============================================================================

struct PresInfo {
    slide_emu_w: f32,
    slide_emu_h: f32,
    sld_rids: Vec<String>,
}

fn parse_presentation_xml(xml: &str) -> Result<PresInfo> {
    let mut scanner = XmlScanner::new(xml);
    let mut slide_emu_w = 12192000.0f32;
    let mut slide_emu_h = 6858000.0f32;
    let mut found_sld_sz = false;
    let mut in_sld_id_lst = false;
    let mut found_sld_id_lst = false;
    let mut sld_rids = Vec::new();

    while let Some(ev) = scanner.next_event().map_err(|_| Error::MalformedDocument)? {
        match ev {
            XmlEvent::Start {
                name,
                attrs_raw,
                depth,
                empty,
            } => {
                let local = xml_local_name(name);
                if depth == 2 && !found_sld_sz && local == "sldSz" {
                    found_sld_sz = true;
                    slide_emu_w = xml_attr(attrs_raw, "cx")
                        .and_then(|v| v.parse::<f32>().ok())
                        .unwrap_or(12192000.0);
                    slide_emu_h = xml_attr(attrs_raw, "cy")
                        .and_then(|v| v.parse::<f32>().ok())
                        .unwrap_or(6858000.0);
                } else if depth == 2 && !found_sld_id_lst && local == "sldIdLst" {
                    found_sld_id_lst = true;
                    if !empty {
                        in_sld_id_lst = true;
                    }
                } else if in_sld_id_lst && depth == 3 && local == "sldId" {
                    if let Some(rid) = xml_attr_prefixed_id(attrs_raw) {
                        sld_rids.push(rid.into_owned());
                    }
                }
            }
            XmlEvent::End { depth } => {
                if in_sld_id_lst && depth == 2 {
                    in_sld_id_lst = false;
                }
            }
            XmlEvent::Text { .. } => {}
        }
    }

    Ok(PresInfo {
        slide_emu_w,
        slide_emu_h,
        sld_rids,
    })
}

fn parse_theme_xml(xml: &str, deck: &mut Deck) {
    let mut scanner = XmlScanner::new(xml);
    let mut scheme_depth: Option<usize> = None;
    let mut scheme_done = false;
    let mut active_slot: Option<u8> = None; // 0=dk1, 1=lt1, 2=accent1, 3=accent2
    let mut slot_set = [false; 4];

    while let Ok(Some(ev)) = scanner.next_event() {
        if scheme_done {
            continue;
        }
        match ev {
            XmlEvent::Start {
                name,
                attrs_raw,
                depth,
                empty,
            } => {
                let local = xml_local_name(name);
                if scheme_depth.is_none() {
                    if local == "clrScheme" {
                        if empty {
                            scheme_done = true;
                        } else {
                            scheme_depth = Some(depth);
                        }
                    }
                } else if let Some(sd) = scheme_depth {
                    if depth == sd + 1 && !empty {
                        active_slot = match local {
                            "dk1" if !slot_set[0] => Some(0),
                            "lt1" if !slot_set[1] => Some(1),
                            "accent1" if !slot_set[2] => Some(2),
                            "accent2" if !slot_set[3] => Some(3),
                            _ => None,
                        };
                    } else if depth == sd + 2 && local == "srgbClr" {
                        if let Some(slot) = active_slot {
                            if !slot_set[slot as usize] {
                                if let Some(val) = xml_attr(attrs_raw, "val") {
                                    if let Some(c) = parse_hex_color(&val) {
                                        match slot {
                                            0 => deck.theme.palette.foreground = c,
                                            1 => deck.theme.palette.background = c,
                                            2 => deck.theme.palette.primary_accent = c,
                                            3 => deck.theme.palette.secondary_accent = c,
                                            _ => {}
                                        }
                                        slot_set[slot as usize] = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            XmlEvent::End { depth } => {
                if let Some(sd) = scheme_depth {
                    if depth == sd {
                        scheme_done = true;
                        scheme_depth = None;
                        active_slot = None;
                    } else if depth == sd + 1 {
                        active_slot = None;
                    }
                }
            }
            XmlEvent::Text { .. } => {}
        }
    }
}

/// Fast bit-exact ASCII integer-to-f32 parser for OOXML integer attributes (EMUs, sz, etc.).
/// Falls back to `str::parse::<f32>()` for decimals, exponents, or magnitudes > 2^24.
#[inline]
fn parse_fast_f32(s: &str) -> Option<f32> {
    let b = s.as_bytes();
    if b.is_empty() {
        return None;
    }
    let (neg, digits) = if b[0] == b'-' {
        (true, &b[1..])
    } else {
        (false, b)
    };
    if !digits.is_empty() && digits.len() <= 8 {
        let mut acc = 0u32;
        let mut all_digits = true;
        for &ch in digits {
            if ch.is_ascii_digit() {
                acc = acc * 10 + (ch - b'0') as u32;
            } else {
                all_digits = false;
                break;
            }
        }
        if all_digits && acc <= 16_777_216 {
            let v = acc as f32;
            return Some(if neg { -v } else { v });
        }
    }
    s.parse::<f32>().ok()
}

#[inline]
fn parse_xy_attrs(attrs_raw: &str) -> (Option<f32>, Option<f32>) {
    let mut x = None;
    let mut y = None;
    let mut pos = 0;
    while let Some((k, v)) = next_attr(attrs_raw, &mut pos) {
        let lk = xml_local_name(k);
        if lk == "x" && x.is_none() {
            x = parse_fast_f32(&decode_entities_cow(v));
        } else if lk == "y" && y.is_none() {
            y = parse_fast_f32(&decode_entities_cow(v));
        }
    }
    (x, y)
}

#[inline]
fn parse_cxcy_attrs(attrs_raw: &str) -> (Option<f32>, Option<f32>) {
    let mut cx = None;
    let mut cy = None;
    let mut pos = 0;
    while let Some((k, v)) = next_attr(attrs_raw, &mut pos) {
        let lk = xml_local_name(k);
        if lk == "cx" && cx.is_none() {
            cx = parse_fast_f32(&decode_entities_cow(v));
        } else if lk == "cy" && cy.is_none() {
            cy = parse_fast_f32(&decode_entities_cow(v));
        }
    }
    (cx, cy)
}

#[inline]
fn parse_rpr_attrs(attrs_raw: &str, px_pt: f32) -> (f32, bool, bool) {
    let mut font_sz = 24.0f32;
    let mut bold = false;
    let mut italic = false;
    let mut seen_sz = false;
    let mut seen_b = false;
    let mut seen_i = false;
    let mut pos = 0;
    while let Some((k, v)) = next_attr(attrs_raw, &mut pos) {
        let lk = xml_local_name(k);
        if lk == "sz" && !seen_sz {
            seen_sz = true;
            if let Some(sz) = parse_fast_f32(&decode_entities_cow(v)) {
                let computed = (sz / 100.0) * px_pt;
                if computed.is_finite() && computed > 0.0 {
                    font_sz = computed.clamp(4.0, 400.0);
                }
            }
        } else if lk == "b" && !seen_b {
            seen_b = true;
            bold = decode_entities_cow(v).as_ref() == "1";
        } else if lk == "i" && !seen_i {
            seen_i = true;
            italic = decode_entities_cow(v).as_ref() == "1";
        }
    }
    (font_sz, bold, italic)
}

fn parse_rels_xml<F: FnMut(&str, &str, &str)>(xml: &str, mut f: F) {
    let mut scanner = XmlScanner::new(xml);
    while let Ok(Some(ev)) = scanner.next_event() {
        if let XmlEvent::Start {
            name,
            attrs_raw,
            depth,
            ..
        } = ev
        {
            if depth == 2 && xml_local_name(name) == "Relationship" {
                let mut id: Option<Cow<'_, str>> = None;
                let mut target: Option<Cow<'_, str>> = None;
                let mut rel_type: Option<Cow<'_, str>> = None;
                let mut pos = 0;
                while let Some((k, v)) = next_attr(attrs_raw, &mut pos) {
                    let lk = xml_local_name(k);
                    if lk == "Id" && id.is_none() {
                        id = Some(decode_entities_cow(v));
                    } else if lk == "Target" && target.is_none() {
                        target = Some(decode_entities_cow(v));
                    } else if lk == "Type" && rel_type.is_none() {
                        rel_type = Some(decode_entities_cow(v));
                    }
                }
                f(
                    id.as_deref().unwrap_or(""),
                    target.as_deref().unwrap_or(""),
                    rel_type.as_deref().unwrap_or(""),
                );
            }
        }
    }
}

fn parse_notes_xml(xml: &str) -> Option<String> {
    let mut scanner = XmlScanner::new(xml);
    let mut notes_text = String::new();
    let mut p_depth: Option<usize> = None;
    let mut t_depth: Option<usize> = None;
    let mut p_text = String::new();

    loop {
        match scanner.next_event() {
            Ok(Some(ev)) => match ev {
                XmlEvent::Start {
                    name,
                    depth,
                    empty,
                    ..
                } => {
                    let local = xml_local_name(name);
                    if p_depth.is_none() && local == "p" && !empty {
                        p_depth = Some(depth);
                        p_text.clear();
                    } else if p_depth.is_some() && t_depth.is_none() && local == "t" && !empty {
                        t_depth = Some(depth);
                    }
                }
                XmlEvent::Text {
                    raw,
                    depth,
                    is_cdata,
                } => {
                    if t_depth == Some(depth) {
                        if is_cdata {
                            p_text.push_str(raw);
                        } else {
                            push_decoded_entities(&mut p_text, raw);
                        }
                    }
                }
                XmlEvent::End { depth } => {
                    if t_depth == Some(depth) {
                        t_depth = None;
                    } else if p_depth == Some(depth) {
                        p_depth = None;
                        let trimmed = p_text.trim();
                        if !trimmed.is_empty() && trimmed != "<#>" {
                            if !notes_text.is_empty() {
                                notes_text.push('\n');
                            }
                            notes_text.push_str(trimmed);
                        }
                    }
                }
            },
            Ok(None) => return Some(notes_text),
            Err(()) => return None,
        }
    }
}

fn parse_external_data_rid(xml: &str) -> Option<String> {
    let mut scanner = XmlScanner::new(xml);
    while let Ok(Some(ev)) = scanner.next_event() {
        if let XmlEvent::Start {
            name, attrs_raw, ..
        } = ev
        {
            if xml_local_name(name) == "externalData" {
                return xml_attr(attrs_raw, "id").map(Cow::into_owned);
            }
        }
    }
    None
}

/// Import PPTX presentation from raw container bytes.
pub fn import_pptx(bytes: &[u8]) -> Result<Deck> {
    let mut archive = ArchiveReader::open(bytes)?;
    let mut total_extracted = 0usize;

    // 1. Read ppt/presentation.xml
    let pres_info = {
        let pres_bytes = archive
            .extract_borrowed("ppt/presentation.xml", &mut total_extracted)
            .ok_or(Error::MalformedDocument)?;
        let pres_str = core::str::from_utf8(pres_bytes).map_err(|_| Error::MalformedDocument)?;
        parse_presentation_xml(pres_str)?
    };

    let slide_emu_w = pres_info.slide_emu_w;
    let slide_emu_h = pres_info.slide_emu_h;

    let ratio = if slide_emu_h > 0.0 {
        slide_emu_w / slide_emu_h
    } else {
        16.0 / 9.0
    };
    let aspect_ratio = if (ratio - 16.0 / 9.0).abs() < 0.08 {
        AspectRatio::Ratio16x9
    } else if (ratio - 16.0 / 10.0).abs() < 0.08 {
        AspectRatio::Ratio16x10
    } else if (ratio - 4.0 / 3.0).abs() < 0.08 {
        AspectRatio::Ratio4x3
    } else {
        AspectRatio::Custom {
            width: 1920.0,
            height: (1920.0 / ratio).max(400.0),
        }
    };

    let mut deck = Deck::new(aspect_ratio);
    deck.slide_emu = Some((slide_emu_w as u64, slide_emu_h as u64));

    // Parse theme colors if present: ppt/theme/theme1.xml
    if let Some(theme_bytes) =
        archive.extract_borrowed("ppt/theme/theme1.xml", &mut total_extracted)
    {
        if let Ok(theme_str) = core::str::from_utf8(theme_bytes) {
            parse_theme_xml(theme_str, &mut deck);
        }
    }

    // 2. Read presentation relationships to map rId -> slide path
    let mut slide_rels: Vec<(String, String)> = Vec::new();
    if let Some(rels_bytes) =
        archive.extract_borrowed("ppt/_rels/presentation.xml.rels", &mut total_extracted)
    {
        if let Ok(rels_str) = core::str::from_utf8(rels_bytes) {
            parse_rels_xml(rels_str, |id, target, rel_type| {
                let is_slide = if rel_type.is_empty() {
                    target.contains("slides/slide")
                } else {
                    rel_type.ends_with("/slide")
                };
                if is_slide {
                    let full_target = if target.starts_with('/') {
                        String::from(target.trim_start_matches('/'))
                    } else if target.starts_with("ppt/") {
                        String::from(target)
                    } else {
                        let mut s = String::with_capacity(4 + target.len());
                        s.push_str("ppt/");
                        s.push_str(target.trim_start_matches('/'));
                        s
                    };
                    slide_rels.push((String::from(id), full_target));
                }
            });
        }
    }

    // Determine slide order from <p:sldIdLst>
    let mut ordered_slide_paths: Vec<String> = Vec::with_capacity(pres_info.sld_rids.len());
    for rid in &pres_info.sld_rids {
        if let Some((_, target)) = slide_rels.iter().find(|(id, _)| id == rid) {
            ordered_slide_paths.push(target.clone());
        }
    }

    if ordered_slide_paths.is_empty() {
        for (_, target) in &slide_rels {
            ordered_slide_paths.push(target.clone());
        }
        if ordered_slide_paths.is_empty() {
            for idx in 0..archive.entry_count() {
                let p = archive.entry_path(idx);
                if p.starts_with("ppt/slides/slide") && p.ends_with(".xml") {
                    ordered_slide_paths.push(String::from(p));
                }
            }
            ordered_slide_paths.sort();
        }
    }

    ordered_slide_paths.truncate(MAX_SLIDES);

    // Cache placeholder frames per layout path so shared layouts/masters are parsed once!
    let mut layout_cache: BTreeMap<String, Vec<PlaceholderFrame>> = BTreeMap::new();
    let deck_w = deck.width();
    let deck_h = deck.height();
    let accents = (
        deck.theme.palette.primary_accent,
        deck.theme.palette.secondary_accent,
    );

    // 3. Parse each slide
    for (slide_idx, slide_path) in ordered_slide_paths.iter().enumerate() {
        let slide_parsed = {
            let Some(slide_data) = archive.extract_borrowed(slide_path, &mut total_extracted)
            else {
                continue;
            };
            let Ok(slide_xml_str) = core::str::from_utf8(slide_data) else {
                continue;
            };
            let Ok(parsed) = parse_slide_single_pass(
                slide_xml_str,
                slide_emu_w,
                slide_emu_h,
                deck_w,
                deck_h,
            ) else {
                continue;
            };
            parsed
        };

        let mut slide = Slide::new((slide_idx + 1) as u64, SlideLayout::Blank);
        slide.transition = slide_parsed.transition;

        // Slide rels for images, charts, notes, layout
        let slide_rels_path = rels_path(slide_path);
        let mut img_rels: Vec<(String, String)> = Vec::new();
        let mut chart_rels: Vec<(String, String)> = Vec::new();
        let mut notes_slide_path: Option<String> = None;
        let mut layout_path: Option<String> = None;
        if let Some(slide_rels_data) =
            archive.extract_borrowed(&slide_rels_path, &mut total_extracted)
        {
            if let Ok(slide_rels_str) = core::str::from_utf8(slide_rels_data) {
                parse_rels_xml(slide_rels_str, |id, target, rel_type| {
                    if rel_type.ends_with("/chart") {
                        chart_rels.push((String::from(id), resolve_relative_path(slide_path, target)));
                    } else if rel_type.ends_with("/image") || target.contains("media/") {
                        img_rels.push((String::from(id), resolve_relative_path(slide_path, target)));
                    } else if rel_type.ends_with("/notesSlide") || target.contains("notesSlide") {
                        notes_slide_path = Some(resolve_relative_path(slide_path, target));
                    } else if rel_type.ends_with("/slideLayout") {
                        layout_path = Some(resolve_relative_path(slide_path, target));
                    }
                });
            }
        }

        // Speaker notes
        if let Some(ref notes_path) = notes_slide_path {
            if let Some(notes_data) = archive.extract_borrowed(notes_path, &mut total_extracted) {
                if let Ok(notes_str) = core::str::from_utf8(notes_data) {
                    if let Some(notes_text) = parse_notes_xml(notes_str) {
                        slide.set_speaker_notes(notes_text);
                    }
                }
            }
        }

        // Cached layout/master placeholder frames
        let inherited: &[PlaceholderFrame] = if let Some(ref lp) = layout_path {
            if !layout_cache.contains_key(lp) {
                let frames = placeholder_frames(&mut archive, lp, &mut total_extracted);
                layout_cache.insert(lp.clone(), frames);
            }
            layout_cache.get(lp).map(|v| v.as_slice()).unwrap_or(&[])
        } else {
            &[]
        };

        // Emit <p:sp> then <p:cxnSp> (exact baseline element & title order)
        for sp in slide_parsed
            .sp_items
            .into_iter()
            .chain(slide_parsed.cxn_items.into_iter())
        {
            let frame = sp.ph_key.as_ref().and_then(|(k_type, k_idx)| {
                inherited
                    .iter()
                    .find(|f| k_idx.is_some() && f.idx == *k_idx)
                    .or_else(|| inherited.iter().find(|f| same_ph_type(&f.ty, k_type)))
                    .map(|f| f.rect)
            });
            finalize_parsed_shape(
                sp,
                frame,
                accents,
                slide_emu_w,
                slide_emu_h,
                deck_w,
                deck_h,
                &mut slide,
            );
        }

        // Emit <p:graphicFrame> (charts & tables)
        for gf in slide_parsed.gf_items {
            if let Some(ref chart_rid) = gf.chart_rid {
                if let Some(chart) = finish_pptx_chart(
                    chart_rid,
                    gf.bounds,
                    &chart_rels,
                    &mut archive,
                    &mut total_extracted,
                ) {
                    slide.add_element(SlideElement::Chart(chart));
                    continue;
                }
            }
            if let Some(table) = gf.table {
                slide.add_element(SlideElement::Table(table));
            }
        }

        // Emit <p:pic>
        for pic in slide_parsed.pic_items {
            if let Some(ref embed_id) = pic.embed_id {
                if let Some((_, img_path)) = img_rels.iter().find(|(id, _)| id == embed_id) {
                    if let Some(bytes) = archive.extract_owned(img_path, &mut total_extracted) {
                        slide.add_element(SlideElement::Image(ImageElement::new(
                            pic.bounds,
                            bytes,
                            FitMode::Contain,
                        )));
                    }
                }
            }
        }

        deck.slides.push(slide);
    }

    if deck.slides.is_empty() {
        deck.add_slide(SlideLayout::TitleSlide);
    }

    Ok(deck)
}

fn resolve_relative_path(base_file: &str, relative: &str) -> String {
    let mut parts: Vec<&str> = base_file.split('/').collect();
    parts.pop();
    for seg in relative.split('/') {
        if seg == "." {
            continue;
        } else if seg == ".." {
            parts.pop();
        } else {
            parts.push(seg);
        }
    }
    parts.join("/")
}

struct PlaceholderFrame {
    ty: String,
    idx: Option<String>,
    rect: [f32; 4],
}

#[inline]
fn same_ph_type(a: &str, b: &str) -> bool {
    #[inline]
    fn norm(t: &str) -> &str {
        match t {
            "ctrTitle" => "title",
            "subTitle" | "obj" => "body",
            o => o,
        }
    }
    norm(a) == norm(b)
}

/// Placeholder frames of a slide layout, with the master's for placeholders the layout
/// leaves unplaced (ECMA-376 19.3.1.36 inheritance).
fn placeholder_frames(
    archive: &mut ArchiveReader<'_>,
    layout: &str,
    total: &mut usize,
) -> Vec<PlaceholderFrame> {
    let mut out: Vec<PlaceholderFrame> = Vec::new();
    let mut part = String::from(layout);
    for _ in 0..2 {
        let ok = {
            let Some(bytes) = archive.extract_borrowed(&part, total) else {
                break;
            };
            let Ok(xml) = core::str::from_utf8(bytes) else {
                break;
            };
            extract_placeholder_frames_from_xml(xml, &mut out)
        };
        if !ok {
            break;
        }
        let rels = rels_path(&part);
        let master_target = {
            let Some(rb) = archive.extract_borrowed(&rels, total) else {
                break;
            };
            let Ok(rx) = core::str::from_utf8(rb) else {
                break;
            };
            let mut found = None;
            parse_rels_xml(rx, |_, target, rel_type| {
                if found.is_none() && rel_type.ends_with("/slideMaster") && !target.is_empty() {
                    found = Some(String::from(target));
                }
            });
            found
        };
        let Some(master) = master_target else {
            break;
        };
        part = resolve_relative_path(&part, &master);
    }
    out
}

fn extract_placeholder_frames_from_xml(xml: &str, out: &mut Vec<PlaceholderFrame>) -> bool {
    let mut scanner = XmlScanner::new(xml);
    let mut sp_depth: Option<usize> = None;
    let mut in_nv_sp_pr = false;
    let mut in_nv_pr = false;
    let mut in_sp_pr = false;
    let mut in_xfrm = false;
    let mut seen_nv_sp_pr = false;
    let mut seen_sp_pr = false;

    let mut ph_key: Option<(String, Option<String>)> = None;
    let mut off_xy: Option<(f32, f32)> = None;
    let mut ext_cxy: Option<(f32, f32)> = None;

    loop {
        match scanner.next_event() {
            Ok(Some(ev)) => match ev {
                XmlEvent::Start {
                    name,
                    attrs_raw,
                    depth,
                    empty,
                } => {
                    let local = xml_local_name(name);
                    if sp_depth.is_none() {
                        if local == "sp" && !empty {
                            sp_depth = Some(depth);
                            in_nv_sp_pr = false;
                            in_nv_pr = false;
                            in_sp_pr = false;
                            in_xfrm = false;
                            seen_nv_sp_pr = false;
                            seen_sp_pr = false;
                            ph_key = None;
                            off_xy = None;
                            ext_cxy = None;
                        }
                    } else if let Some(sd) = sp_depth {
                        if depth == sd + 1 {
                            if local == "nvSpPr" && !seen_nv_sp_pr {
                                seen_nv_sp_pr = true;
                                in_nv_sp_pr = !empty;
                            } else if local == "spPr" && !seen_sp_pr {
                                seen_sp_pr = true;
                                in_sp_pr = !empty;
                            }
                        } else if depth == sd + 2 {
                            if in_nv_sp_pr && local == "nvPr" {
                                in_nv_pr = !empty;
                            } else if in_sp_pr && local == "xfrm" {
                                in_xfrm = !empty;
                            }
                        } else if depth == sd + 3 {
                            if in_nv_pr && local == "ph" && ph_key.is_none() {
                                let ty = xml_attr(attrs_raw, "type")
                                    .map(Cow::into_owned)
                                    .unwrap_or_else(|| String::from("body"));
                                let idx = xml_attr(attrs_raw, "idx").map(Cow::into_owned);
                                ph_key = Some((ty, idx));
                            } else if in_xfrm && local == "off" && off_xy.is_none() {
                                if let (Some(x), Some(y)) = (
                                    xml_attr(attrs_raw, "x").and_then(|v| v.parse::<f32>().ok()),
                                    xml_attr(attrs_raw, "y").and_then(|v| v.parse::<f32>().ok()),
                                ) {
                                    off_xy = Some((x, y));
                                }
                            } else if in_xfrm && local == "ext" && ext_cxy.is_none() {
                                if let (Some(cx), Some(cy)) = (
                                    xml_attr(attrs_raw, "cx").and_then(|v| v.parse::<f32>().ok()),
                                    xml_attr(attrs_raw, "cy").and_then(|v| v.parse::<f32>().ok()),
                                ) {
                                    ext_cxy = Some((cx, cy));
                                }
                            }
                        }
                    }
                }
                XmlEvent::End { depth } => {
                    if let Some(sd) = sp_depth {
                        if depth == sd {
                            if let (Some((t, idx)), Some((x, y)), Some((cx, cy))) =
                                (ph_key.take(), off_xy.take(), ext_cxy.take())
                            {
                                let exists = out.iter().any(|o| {
                                    (idx.is_some() && o.idx == idx)
                                        || (o.idx.is_none() && idx.is_none() && o.ty == t)
                                });
                                if !exists {
                                    out.push(PlaceholderFrame {
                                        ty: t,
                                        idx,
                                        rect: [x, y, cx, cy],
                                    });
                                }
                            }
                            sp_depth = None;
                        } else if depth == sd + 1 {
                            in_nv_sp_pr = false;
                            in_nv_pr = false;
                            in_sp_pr = false;
                            in_xfrm = false;
                        } else if depth == sd + 2 {
                            in_nv_pr = false;
                            in_xfrm = false;
                        }
                    }
                }
                XmlEvent::Text { .. } => {}
            },
            Ok(None) => return true,
            Err(()) => return false,
        }
    }
}

#[derive(Clone, Copy)]
struct StyleRef {
    idx: u32,
    srgb: Option<Color>,
    scheme_is_accent2: bool,
    has_scheme: bool,
    shade: Option<f32>,
}

impl StyleRef {
    fn resolve(&self, accents: (Color, Color)) -> Option<Color> {
        if let Some(c) = self.srgb {
            return Some(c);
        }
        if !self.has_scheme {
            return None;
        }
        let base = if self.scheme_is_accent2 {
            accents.1
        } else {
            accents.0
        };
        match self.shade {
            Some(k) => {
                let k = (k / 100_000.0).clamp(0.0, 1.0);
                Some(Color::rgb(
                    (base.r() as f32 * k) as u8,
                    (base.g() as f32 * k) as u8,
                    (base.b() as f32 * k) as u8,
                ))
            }
            None => Some(base),
        }
    }
}

struct ParsedShape {
    is_cxn: bool,
    ph_key: Option<(String, Option<String>)>,
    is_title_ph: bool,
    has_xfrm: bool,
    xfrm_x: Option<f32>,
    xfrm_y: Option<f32>,
    xfrm_cx: Option<f32>,
    xfrm_cy: Option<f32>,
    shape_kind: Option<ShapeKind>,
    fill_color: Option<Color>,
    stroke: Option<StrokeStyle>,
    paragraphs: Vec<Paragraph>,
    fill_ref: Option<StyleRef>,
    ln_ref: Option<StyleRef>,
}

struct ParsedGraphicFrame {
    bounds: Rect,
    chart_rid: Option<String>,
    table: Option<TableElement>,
}

struct ParsedPic {
    bounds: Rect,
    embed_id: Option<String>,
}

struct ParsedSlide {
    transition: Transition,
    sp_items: Vec<ParsedShape>,
    cxn_items: Vec<ParsedShape>,
    gf_items: Vec<ParsedGraphicFrame>,
    pic_items: Vec<ParsedPic>,
}

fn parse_slide_single_pass(
    xml: &str,
    emu_w: f32,
    emu_h: f32,
    deck_w: f32,
    deck_h: f32,
) -> core::result::Result<ParsedSlide, ()> {
    let mut scanner = XmlScanner::new(xml);
    let px_pt = px_per_pt(emu_h, deck_h);

    let mut transition = Transition::None;
    let mut trans_depth: Option<usize> = None;
    let mut trans_found = false;

    let mut sp_items: Vec<ParsedShape> = Vec::new();
    let mut cxn_items: Vec<ParsedShape> = Vec::new();
    let mut gf_items: Vec<ParsedGraphicFrame> = Vec::new();
    let mut pic_items: Vec<ParsedPic> = Vec::new();

    // Active shape (<sp> or <cxnSp>) state
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SpSub {
        None,
        NvSpPr,
        SpPr,
        TxBody,
        Style,
    }
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SpPrSub {
        None,
        Xfrm,
        SolidFill,
        Ln,
    }
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum StyleSub {
        None,
        FillRef,
        LnRef,
    }

    let mut cur_sp: Option<(usize, ParsedShape)> = None;
    let mut sp_sub = SpSub::None;
    let mut sp_seen_nv = false;
    let mut sp_seen_pr = false;
    let mut sp_seen_tx = false;
    let mut sp_seen_style = false;
    let mut in_nv_pr = false;
    let mut sp_pr_sub = SpPrSub::None;
    let mut in_ln_fill = false;
    let mut cur_ln_w = 12700.0f32;
    let mut cur_ln_clr = Color::BLACK;
    let mut style_sub = StyleSub::None;
    let mut in_style_scheme = false;
    let mut cur_style_ref: Option<StyleRef> = None;

    // Text body state inside <sp>
    let mut cur_para: Option<Paragraph> = None;
    let mut in_run = false;
    let mut in_rpr = false;
    let mut in_rpr_fill = false;
    let mut in_run_t = false;
    let mut run_text = String::new();
    let mut run_font_sz = 24.0f32;
    let mut run_bold = false;
    let mut run_italic = false;
    let mut run_color: Option<Color> = None;

    // Active <graphicFrame> state
    let mut cur_gf_depth: Option<usize> = None;
    let mut gf_in_xfrm = false;
    let mut gf_has_xfrm = false;
    let mut gf_x = 0.0f32;
    let mut gf_y = 0.0f32;
    let mut gf_cx = 1000.0f32;
    let mut gf_cy = 1000.0f32;
    let mut gf_chart_rid: Option<String> = None;
    let mut gf_tbl_depth: Option<usize> = None;
    let mut gf_tbl_done = false;
    let mut gf_tr_depth: Option<usize> = None;
    let mut gf_tc_depth: Option<usize> = None;
    let mut gf_t_depth: Option<usize> = None;
    let mut gf_rows: Vec<Vec<String>> = Vec::new();
    let mut gf_first_row_direct_tcs = 0usize;
    let mut gf_cell_text = String::new();

    // Active <pic> state
    let mut cur_pic_depth: Option<usize> = None;
    let mut pic_in_sp_pr = false;
    let mut pic_in_xfrm = false;
    let mut pic_has_xfrm = false;
    let mut pic_x = 0.0f32;
    let mut pic_y = 0.0f32;
    let mut pic_cx = 1000.0f32;
    let mut pic_cy = 1000.0f32;
    let mut pic_in_blip_fill = false;
    let mut pic_embed_id: Option<String> = None;

    while let Some(ev) = scanner.next_event()? {
        match ev {
            XmlEvent::Start {
                name,
                attrs_raw,
                depth,
                empty,
            } => {
                let local = xml_local_name(name);

                // Transition (first <transition> only)
                if !trans_found {
                    if let Some(td) = trans_depth {
                        if depth == td + 1 {
                            match local {
                                "dissolve" => transition = Transition::Dissolve,
                                "push" => {
                                    transition = if xml_attr(attrs_raw, "dir").as_deref() == Some("r")
                                    {
                                        Transition::PushRight
                                    } else {
                                        Transition::PushLeft
                                    };
                                }
                                "wipe" => transition = Transition::WipeRight,
                                "zoom" => transition = Transition::ZoomIn,
                                "fade" => transition = Transition::Fade,
                                _ => {}
                            }
                        }
                    } else if local == "transition" {
                        if empty {
                            trans_found = true;
                        } else {
                            trans_depth = Some(depth);
                        }
                    }
                }

                // Inside <sp> or <cxnSp>
                if let Some((sd, ref mut sp)) = cur_sp {
                    if depth == sd + 1 {
                        sp_sub = match local {
                            "nvSpPr" if !sp_seen_nv => {
                                sp_seen_nv = true;
                                if empty { SpSub::None } else { SpSub::NvSpPr }
                            }
                            "spPr" if !sp_seen_pr => {
                                sp_seen_pr = true;
                                if empty { SpSub::None } else { SpSub::SpPr }
                            }
                            "txBody" if !sp_seen_tx => {
                                sp_seen_tx = true;
                                if empty { SpSub::None } else { SpSub::TxBody }
                            }
                            "style" if !sp_seen_style => {
                                sp_seen_style = true;
                                if empty { SpSub::None } else { SpSub::Style }
                            }
                            _ => SpSub::None,
                        };
                    } else {
                        match sp_sub {
                            SpSub::NvSpPr => {
                                if depth == sd + 2 && local == "nvPr" {
                                    in_nv_pr = !empty;
                                } else if in_nv_pr && depth == sd + 3 && local == "ph" && sp.ph_key.is_none() {
                                    let raw_type = xml_attr(attrs_raw, "type");
                                    let title_t = raw_type.as_deref().unwrap_or("title");
                                    sp.is_title_ph = title_t == "title" || title_t == "ctrTitle";
                                    let key_t = raw_type
                                        .map(Cow::into_owned)
                                        .unwrap_or_else(|| String::from("body"));
                                    let key_idx = xml_attr(attrs_raw, "idx").map(Cow::into_owned);
                                    sp.ph_key = Some((key_t, key_idx));
                                }
                            }
                            SpSub::SpPr => {
                                if depth == sd + 2 {
                                    match local {
                                        "xfrm" if !sp.has_xfrm => {
                                            sp.has_xfrm = true;
                                            sp_pr_sub = if empty { SpPrSub::None } else { SpPrSub::Xfrm };
                                        }
                                        "prstGeom" if sp.shape_kind.is_none() => {
                                            if let Some(prst) = xml_attr(attrs_raw, "prst") {
                                                sp.shape_kind = Some(match prst.as_ref() {
                                                    "roundRect" => ShapeKind::RoundedRect { radius: 16.0 },
                                                    "ellipse" => ShapeKind::Ellipse,
                                                    "line" | "straightConnector1" => ShapeKind::Line,
                                                    "rightArrow" => ShapeKind::Arrow,
                                                    _ => ShapeKind::Rect,
                                                });
                                            }
                                            sp_pr_sub = SpPrSub::None;
                                        }
                                        "solidFill" if sp.fill_color.is_none() => {
                                            sp_pr_sub = if empty { SpPrSub::None } else { SpPrSub::SolidFill };
                                        }
                                        "ln" if sp.stroke.is_none() => {
                                            cur_ln_w = xml_attr(attrs_raw, "w")
                                                .and_then(|v| parse_fast_f32(&v))
                                                .unwrap_or(12700.0);
                                            cur_ln_clr = Color::BLACK;
                                            in_ln_fill = false;
                                            if empty {
                                                sp.stroke = Some(StrokeStyle {
                                                    color: cur_ln_clr,
                                                    width: emu_to_pixels(cur_ln_w, emu_w, deck_w).max(1.0),
                                                });
                                                sp_pr_sub = SpPrSub::None;
                                            } else {
                                                sp_pr_sub = SpPrSub::Ln;
                                            }
                                        }
                                        _ => sp_pr_sub = SpPrSub::None,
                                    }
                                } else if depth == sd + 3 {
                                    match sp_pr_sub {
                                        SpPrSub::Xfrm => {
                                            if local == "off" {
                                                let (ox, oy) = parse_xy_attrs(attrs_raw);
                                                if sp.xfrm_x.is_none() {
                                                    sp.xfrm_x = ox;
                                                }
                                                if sp.xfrm_y.is_none() {
                                                    sp.xfrm_y = oy;
                                                }
                                            } else if local == "ext" {
                                                let (ecx, ecy) = parse_cxcy_attrs(attrs_raw);
                                                if sp.xfrm_cx.is_none() {
                                                    sp.xfrm_cx = ecx;
                                                }
                                                if sp.xfrm_cy.is_none() {
                                                    sp.xfrm_cy = ecy;
                                                }
                                            }
                                        }
                                        SpPrSub::SolidFill => {
                                            if local == "srgbClr" && sp.fill_color.is_none() {
                                                if let Some(val) = xml_attr(attrs_raw, "val") {
                                                    sp.fill_color = parse_hex_color(&val);
                                                }
                                            }
                                        }
                                        SpPrSub::Ln => {
                                            if local == "solidFill" && !empty {
                                                in_ln_fill = true;
                                            }
                                        }
                                        SpPrSub::None => {}
                                    }
                                } else if depth == sd + 4
                                    && sp_pr_sub == SpPrSub::Ln
                                    && in_ln_fill
                                    && local == "srgbClr"
                                {
                                    if let Some(val) = xml_attr(attrs_raw, "val") {
                                        if let Some(c) = parse_hex_color(&val) {
                                            cur_ln_clr = c;
                                        }
                                    }
                                }
                            }
                            SpSub::TxBody => {
                                if depth == sd + 2 && local == "p" {
                                    if !empty {
                                        cur_para = Some(Paragraph::new());
                                    }
                                } else if cur_para.is_some() {
                                    if depth == sd + 3 {
                                        if local == "pPr" {
                                            if let Some(ref mut p) = cur_para {
                                                if let Some(lvl) = xml_attr(attrs_raw, "lvl")
                                                    .and_then(|v| v.parse::<u8>().ok())
                                                {
                                                    p.bullet_level = lvl.min(8).saturating_add(1);
                                                }
                                                if let Some(algn) = xml_attr(attrs_raw, "algn") {
                                                    p.alignment = match algn.as_ref() {
                                                        "ctr" => TextAlign::Center,
                                                        "r" => TextAlign::Right,
                                                        "just" => TextAlign::Justify,
                                                        _ => TextAlign::Left,
                                                    };
                                                }
                                            }
                                        } else if local == "r" && !empty {
                                            in_run = true;
                                            in_rpr = false;
                                            in_rpr_fill = false;
                                            in_run_t = false;
                                            run_text.clear();
                                            run_font_sz = 24.0;
                                            run_bold = false;
                                            run_italic = false;
                                            run_color = None;
                                        }
                                    } else if in_run && depth == sd + 4 {
                                        if local == "rPr" {
                                            let (fsz, b, it) = parse_rpr_attrs(attrs_raw, px_pt);
                                            run_font_sz = fsz;
                                            run_bold = b;
                                            run_italic = it;
                                            in_rpr = !empty;
                                            in_rpr_fill = false;
                                        } else if local == "t" && !empty {
                                            in_run_t = true;
                                        }
                                    } else if in_rpr && depth == sd + 5 && local == "solidFill" && !empty {
                                        in_rpr_fill = true;
                                    } else if in_rpr_fill && depth == sd + 6 && local == "srgbClr" {
                                        if let Some(val) = xml_attr(attrs_raw, "val") {
                                            run_color = parse_hex_color(&val);
                                        }
                                    }
                                }
                            }
                            SpSub::Style => {
                                if depth == sd + 2 {
                                    if local == "fillRef" && sp.fill_ref.is_none() {
                                        let idx = xml_attr(attrs_raw, "idx")
                                            .and_then(|v| v.parse::<u32>().ok())
                                            .unwrap_or(0);
                                        let sr = StyleRef {
                                            idx,
                                            srgb: None,
                                            scheme_is_accent2: false,
                                            has_scheme: false,
                                            shade: None,
                                        };
                                        if empty {
                                            sp.fill_ref = Some(sr);
                                            style_sub = StyleSub::None;
                                        } else {
                                            cur_style_ref = Some(sr);
                                            style_sub = StyleSub::FillRef;
                                            in_style_scheme = false;
                                        }
                                    } else if local == "lnRef" && sp.ln_ref.is_none() {
                                        let idx = xml_attr(attrs_raw, "idx")
                                            .and_then(|v| v.parse::<u32>().ok())
                                            .unwrap_or(0);
                                        let sr = StyleRef {
                                            idx,
                                            srgb: None,
                                            scheme_is_accent2: false,
                                            has_scheme: false,
                                            shade: None,
                                        };
                                        if empty {
                                            sp.ln_ref = Some(sr);
                                            style_sub = StyleSub::None;
                                        } else {
                                            cur_style_ref = Some(sr);
                                            style_sub = StyleSub::LnRef;
                                            in_style_scheme = false;
                                        }
                                    }
                                } else if style_sub != StyleSub::None {
                                    if depth == sd + 3 {
                                        if let Some(ref mut sr) = cur_style_ref {
                                            if local == "srgbClr" && sr.srgb.is_none() {
                                                if let Some(val) = xml_attr(attrs_raw, "val") {
                                                    sr.srgb = parse_hex_color(&val);
                                                }
                                            } else if local == "schemeClr" && !sr.has_scheme {
                                                sr.has_scheme = true;
                                                sr.scheme_is_accent2 =
                                                    xml_attr(attrs_raw, "val").as_deref()
                                                        == Some("accent2");
                                                in_style_scheme = !empty;
                                            }
                                        }
                                    } else if depth == sd + 4 && in_style_scheme && local == "shade" {
                                        if let Some(ref mut sr) = cur_style_ref {
                                            if sr.shade.is_none() {
                                                sr.shade = xml_attr(attrs_raw, "val")
                                                    .and_then(|v| v.parse::<f32>().ok());
                                            }
                                        }
                                    }
                                }
                            }
                            SpSub::None => {}
                        }
                    }
                    continue;
                }

                // Inside <graphicFrame>
                if let Some(gd) = cur_gf_depth {
                    if depth == gd + 1 && local == "xfrm" {
                        gf_has_xfrm = true;
                        gf_in_xfrm = !empty;
                    } else if gf_in_xfrm && depth == gd + 2 {
                        if local == "off" {
                            let (ox, oy) = parse_xy_attrs(attrs_raw);
                            gf_x = ox.unwrap_or(0.0);
                            gf_y = oy.unwrap_or(0.0);
                        } else if local == "ext" {
                            let (ecx, ecy) = parse_cxcy_attrs(attrs_raw);
                            gf_cx = ecx.unwrap_or(1000.0);
                            gf_cy = ecy.unwrap_or(1000.0);
                        }
                    }
                    if gf_chart_rid.is_none() && local == "chart" {
                        if let Some(id) = xml_attr(attrs_raw, "id") {
                            gf_chart_rid = Some(id.into_owned());
                        }
                    }
                    if !gf_tbl_done {
                        if gf_tbl_depth.is_none() {
                            if local == "tbl" {
                                if empty {
                                    gf_tbl_done = true;
                                } else {
                                    gf_tbl_depth = Some(depth);
                                }
                            }
                        } else if gf_tr_depth.is_none() {
                            if local == "tr" && gf_rows.len() < 50 {
                                gf_rows.push(Vec::new());
                                if !empty {
                                    gf_tr_depth = Some(depth);
                                }
                            }
                        } else if let Some(trd) = gf_tr_depth {
                            if gf_tc_depth.is_none() && local == "tc" {
                                if gf_rows.len() == 1 && depth == trd + 1 {
                                    gf_first_row_direct_tcs += 1;
                                }
                                let row_len = gf_rows.last().map_or(0, |r| r.len());
                                if row_len < 50 {
                                    if empty {
                                        if let Some(row) = gf_rows.last_mut() {
                                            row.push(String::new());
                                        }
                                    } else {
                                        gf_tc_depth = Some(depth);
                                        gf_cell_text.clear();
                                    }
                                }
                            } else if gf_tc_depth.is_some()
                                && gf_t_depth.is_none()
                                && local == "t"
                                && !empty
                            {
                                gf_t_depth = Some(depth);
                            }
                        }
                    }
                    continue;
                }

                // Inside <pic>
                if let Some(pd) = cur_pic_depth {
                    if depth == pd + 1 {
                        if local == "spPr" {
                            pic_in_sp_pr = !empty;
                        } else if local == "blipFill" {
                            pic_in_blip_fill = !empty;
                        }
                    } else if depth == pd + 2 {
                        if pic_in_sp_pr && local == "xfrm" {
                            pic_has_xfrm = true;
                            pic_in_xfrm = !empty;
                        } else if pic_in_blip_fill && local == "blip" && pic_embed_id.is_none() {
                            pic_embed_id = xml_attr(attrs_raw, "embed").map(Cow::into_owned);
                        }
                    } else if depth == pd + 3 && pic_in_xfrm {
                        if local == "off" {
                            let (ox, oy) = parse_xy_attrs(attrs_raw);
                            pic_x = ox.unwrap_or(0.0);
                            pic_y = oy.unwrap_or(0.0);
                        } else if local == "ext" {
                            let (ecx, ecy) = parse_cxcy_attrs(attrs_raw);
                            pic_cx = ecx.unwrap_or(1000.0);
                            pic_cy = ecy.unwrap_or(1000.0);
                        }
                    }
                    continue;
                }

                // Top-level element entry (inside spTree / grpSp)
                match local {
                    "sp" | "cxnSp" => {
                        let is_cxn = local == "cxnSp";
                        let ps = ParsedShape {
                            is_cxn,
                            ph_key: None,
                            is_title_ph: false,
                            has_xfrm: false,
                            xfrm_x: None,
                            xfrm_y: None,
                            xfrm_cx: None,
                            xfrm_cy: None,
                            shape_kind: None,
                            fill_color: None,
                            stroke: None,
                            paragraphs: Vec::new(),
                            fill_ref: None,
                            ln_ref: None,
                        };
                        if empty {
                            if is_cxn {
                                cxn_items.push(ps);
                            } else {
                                sp_items.push(ps);
                            }
                        } else {
                            cur_sp = Some((depth, ps));
                            sp_sub = SpSub::None;
                            sp_seen_nv = false;
                            sp_seen_pr = false;
                            sp_seen_tx = false;
                            sp_seen_style = false;
                            in_nv_pr = false;
                            sp_pr_sub = SpPrSub::None;
                            in_ln_fill = false;
                            style_sub = StyleSub::None;
                            in_style_scheme = false;
                            cur_style_ref = None;
                            cur_para = None;
                            in_run = false;
                            in_rpr = false;
                            in_rpr_fill = false;
                            in_run_t = false;
                        }
                    }
                    "graphicFrame" => {
                        if !empty {
                            cur_gf_depth = Some(depth);
                            gf_in_xfrm = false;
                            gf_has_xfrm = false;
                            gf_x = 0.0;
                            gf_y = 0.0;
                            gf_cx = 1000.0;
                            gf_cy = 1000.0;
                            gf_chart_rid = None;
                            gf_tbl_depth = None;
                            gf_tbl_done = false;
                            gf_tr_depth = None;
                            gf_tc_depth = None;
                            gf_t_depth = None;
                            gf_rows.clear();
                            gf_first_row_direct_tcs = 0;
                        }
                    }
                    "pic" => {
                        if !empty {
                            cur_pic_depth = Some(depth);
                            pic_in_sp_pr = false;
                            pic_in_xfrm = false;
                            pic_has_xfrm = false;
                            pic_x = 0.0;
                            pic_y = 0.0;
                            pic_cx = 1000.0;
                            pic_cy = 1000.0;
                            pic_in_blip_fill = false;
                            pic_embed_id = None;
                        }
                    }
                    _ => {}
                }
            }
            XmlEvent::Text {
                raw,
                depth,
                is_cdata,
            } => {
                if in_run_t {
                    if let Some((sd, _)) = cur_sp {
                        if depth == sd + 4 {
                            if is_cdata {
                                run_text.push_str(raw);
                            } else {
                                push_decoded_entities(&mut run_text, raw);
                            }
                        }
                    }
                } else if gf_t_depth == Some(depth) {
                    if is_cdata {
                        gf_cell_text.push_str(raw);
                    } else {
                        push_decoded_entities(&mut gf_cell_text, raw);
                    }
                }
            }
            XmlEvent::End { depth } => {
                if trans_depth == Some(depth) {
                    trans_depth = None;
                    trans_found = true;
                }

                if let Some((sd, _)) = cur_sp {
                    if depth == sd {
                        let (_, ps) = cur_sp.take().unwrap();
                        if ps.is_cxn {
                            cxn_items.push(ps);
                        } else {
                            sp_items.push(ps);
                        }
                        sp_sub = SpSub::None;
                        cur_para = None;
                        in_run = false;
                        in_run_t = false;
                    } else if depth == sd + 1 {
                        sp_sub = SpSub::None;
                        in_nv_pr = false;
                        sp_pr_sub = SpPrSub::None;
                        in_ln_fill = false;
                        style_sub = StyleSub::None;
                        in_style_scheme = false;
                        cur_para = None;
                        in_run = false;
                        in_run_t = false;
                    } else if depth == sd + 2 {
                        match sp_sub {
                            SpSub::NvSpPr => in_nv_pr = false,
                            SpSub::SpPr => {
                                if sp_pr_sub == SpPrSub::Ln {
                                    if let Some((_, ref mut sp)) = cur_sp {
                                        sp.stroke = Some(StrokeStyle {
                                            color: cur_ln_clr,
                                            width: emu_to_pixels(cur_ln_w, emu_w, deck_w).max(1.0),
                                        });
                                    }
                                    in_ln_fill = false;
                                }
                                sp_pr_sub = SpPrSub::None;
                            }
                            SpSub::TxBody => {
                                if let Some(p) = cur_para.take() {
                                    if !p.runs.is_empty() {
                                        if let Some((_, ref mut sp)) = cur_sp {
                                            sp.paragraphs.push(p);
                                        }
                                    }
                                }
                                in_run = false;
                                in_rpr = false;
                                in_rpr_fill = false;
                                in_run_t = false;
                            }
                            SpSub::Style => {
                                if let Some(sr) = cur_style_ref.take() {
                                    if let Some((_, ref mut sp)) = cur_sp {
                                        match style_sub {
                                            StyleSub::FillRef => sp.fill_ref = Some(sr),
                                            StyleSub::LnRef => sp.ln_ref = Some(sr),
                                            StyleSub::None => {}
                                        }
                                    }
                                }
                                style_sub = StyleSub::None;
                                in_style_scheme = false;
                            }
                            SpSub::None => {}
                        }
                    } else if depth == sd + 3 {
                        match sp_sub {
                            SpSub::SpPr if sp_pr_sub == SpPrSub::Ln => in_ln_fill = false,
                            SpSub::TxBody if in_run => {
                                in_run = false;
                                in_rpr = false;
                                in_rpr_fill = false;
                                in_run_t = false;
                                if !run_text.is_empty() {
                                    if let Some(ref mut p) = cur_para {
                                        let mut run =
                                            TextRun::plain(core::mem::take(&mut run_text), run_font_sz);
                                        if run_bold {
                                            run = run.bold();
                                        }
                                        if run_italic {
                                            run = run.italic();
                                        }
                                        if let Some(c) = run_color {
                                            run = run.with_color(c);
                                        }
                                        p.push_run(run);
                                    }
                                }
                            }
                            SpSub::Style => in_style_scheme = false,
                            _ => {}
                        }
                    } else if depth == sd + 4 && sp_sub == SpSub::TxBody && in_run {
                        in_rpr = false;
                        in_rpr_fill = false;
                        in_run_t = false;
                    } else if depth == sd + 5 && sp_sub == SpSub::TxBody && in_rpr {
                        in_rpr_fill = false;
                    }
                    continue;
                }

                if let Some(gd) = cur_gf_depth {
                    if gf_t_depth == Some(depth) {
                        gf_t_depth = None;
                    } else if gf_tc_depth == Some(depth) {
                        gf_tc_depth = None;
                        if let Some(row) = gf_rows.last_mut() {
                            row.push(core::mem::take(&mut gf_cell_text));
                        }
                    } else if gf_tr_depth == Some(depth) {
                        gf_tr_depth = None;
                    } else if gf_tbl_depth == Some(depth) {
                        gf_tbl_depth = None;
                        gf_tbl_done = true;
                    } else if depth == gd + 1 {
                        gf_in_xfrm = false;
                    } else if depth == gd {
                        let bounds = if gf_has_xfrm {
                            Rect::new(
                                emu_to_pixels(gf_x, emu_w, deck_w),
                                emu_to_pixels(gf_y, emu_h, deck_h),
                                emu_to_pixels(gf_cx, emu_w, deck_w).max(20.0),
                                emu_to_pixels(gf_cy, emu_h, deck_h).max(20.0),
                            )
                        } else {
                            Rect::new(100.0, 100.0, 600.0, 300.0)
                        };
                        let table = if !gf_rows.is_empty() {
                            let rows_count = gf_rows.len().min(50);
                            let cols_count = gf_first_row_direct_tcs.min(50).max(1);
                            let mut t = TableElement::new(bounds, rows_count, cols_count);
                            for (r, row) in gf_rows.iter().enumerate().take(rows_count) {
                                for (c, cell_str) in row.iter().enumerate().take(cols_count) {
                                    let mut cell = TableCell::new(cell_str.trim());
                                    cell.bold = r == 0;
                                    t.set_cell(r, c, cell);
                                }
                            }
                            Some(t)
                        } else {
                            None
                        };
                        gf_items.push(ParsedGraphicFrame {
                            bounds,
                            chart_rid: gf_chart_rid.take(),
                            table,
                        });
                        cur_gf_depth = None;
                    }
                    continue;
                }

                if let Some(pd) = cur_pic_depth {
                    if depth == pd {
                        let bounds = if pic_has_xfrm {
                            Rect::new(
                                emu_to_pixels(pic_x, emu_w, deck_w),
                                emu_to_pixels(pic_y, emu_h, deck_h),
                                emu_to_pixels(pic_cx, emu_w, deck_w).max(0.0),
                                emu_to_pixels(pic_cy, emu_h, deck_h).max(0.0),
                            )
                        } else {
                            Rect::new(0.0, 0.0, 300.0, 200.0)
                        };
                        pic_items.push(ParsedPic {
                            bounds,
                            embed_id: pic_embed_id.take(),
                        });
                        cur_pic_depth = None;
                    } else if depth == pd + 1 {
                        pic_in_sp_pr = false;
                        pic_in_xfrm = false;
                        pic_in_blip_fill = false;
                    } else if depth == pd + 2 {
                        pic_in_xfrm = false;
                    }
                }
            }
        }
    }

    Ok(ParsedSlide {
        transition,
        sp_items,
        cxn_items,
        gf_items,
        pic_items,
    })
}

#[allow(clippy::too_many_arguments)]
fn finalize_parsed_shape(
    sp: ParsedShape,
    inherited: Option<[f32; 4]>,
    accents: (Color, Color),
    emu_w: f32,
    emu_h: f32,
    deck_w: f32,
    deck_h: f32,
    slide: &mut Slide,
) {
    let mut bounds = Rect::new(0.0, 0.0, 200.0, 100.0);
    let full_xfrm = sp.xfrm_x.is_some()
        && sp.xfrm_y.is_some()
        && sp.xfrm_cx.is_some()
        && sp.xfrm_cy.is_some();
    if !full_xfrm {
        if let Some([x, y, cx, cy]) = inherited {
            bounds = Rect::new(
                emu_to_pixels(x, emu_w, deck_w),
                emu_to_pixels(y, emu_h, deck_h),
                emu_to_pixels(cx, emu_w, deck_w).max(0.0),
                emu_to_pixels(cy, emu_h, deck_h).max(0.0),
            );
        }
    }
    if sp.has_xfrm {
        let x = sp.xfrm_x.unwrap_or(0.0);
        let y = sp.xfrm_y.unwrap_or(0.0);
        let cx = sp.xfrm_cx.unwrap_or(1000.0);
        let cy = sp.xfrm_cy.unwrap_or(1000.0);
        bounds = Rect::new(
            emu_to_pixels(x, emu_w, deck_w),
            emu_to_pixels(y, emu_h, deck_h),
            emu_to_pixels(cx, emu_w, deck_w).max(0.0),
            emu_to_pixels(cy, emu_h, deck_h).max(0.0),
        );
    }

    let mut shape_kind = sp.shape_kind;
    let mut fill_color = sp.fill_color;
    let mut stroke = sp.stroke;

    let text_box = if !sp.paragraphs.is_empty() {
        let mut tb = TextBox::new(bounds);
        tb.paragraphs = sp.paragraphs;
        if slide.title.is_empty() || sp.is_title_ph {
            slide.title = tb.plain_text();
        }
        Some(tb)
    } else {
        None
    };

    if sp.is_cxn {
        shape_kind = Some(ShapeKind::Line);
    }

    if fill_color.is_none() && !sp.is_cxn {
        if let Some(ref fr) = sp.fill_ref {
            if fr.idx > 0 {
                fill_color = fr.resolve(accents);
            }
        }
    }
    if stroke.is_none() {
        if let Some(ref lr) = sp.ln_ref {
            if lr.idx > 0 {
                let w = [9_525.0, 25_400.0, 38_100.0][(lr.idx as usize).clamp(1, 3) - 1];
                stroke = lr.resolve(accents).map(|color| StrokeStyle {
                    color,
                    width: emu_to_pixels(w, emu_w, deck_w).max(1.0),
                });
            }
        }
    }
    if shape_kind == Some(ShapeKind::Line) && stroke.is_none() {
        stroke = Some(StrokeStyle {
            color: Color::BLACK,
            width: 1.0,
        });
    }

    if let Some(kind) = shape_kind {
        if fill_color.is_some() || stroke.is_some() {
            slide.add_element(SlideElement::Shape(Shape {
                kind,
                bounds,
                fill: fill_color,
                stroke,
                magic_key: None,
            }));
        }
    }

    if let Some(tb) = text_box {
        slide.add_element(SlideElement::TextBox(tb));
    }
}

/// The part's relationships file: `a/b/c.xml` -> `a/b/_rels/c.xml.rels`.
fn rels_path(part: &str) -> String {
    match part.rsplit_once('/') {
        Some((dir, file)) => {
            let mut s = String::with_capacity(dir.len() + 7 + file.len() + 5);
            s.push_str(dir);
            s.push_str("/_rels/");
            s.push_str(file);
            s.push_str(".rels");
            s
        }
        None => {
            let mut s = String::with_capacity(6 + part.len() + 5);
            s.push_str("_rels/");
            s.push_str(part);
            s.push_str(".rels");
            s
        }
    }
}

/// The `r:id`s a part's XML refers to.
fn rel_ids(xml: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(i) = rest.find("r:id=\"") {
        rest = &rest[i + 6..];
        if let Some(e) = rest.find('"') {
            out.push(&rest[..e]);
            rest = &rest[e..];
        }
    }
    out
}

fn finish_pptx_chart(
    chart_rid: &str,
    bounds: Rect,
    chart_rels: &[(String, String)],
    archive: &mut ArchiveReader<'_>,
    total_extracted: &mut usize,
) -> Option<crate::chart::ChartElement> {
    let (_, path) = chart_rels.iter().find(|(i, _)| i == chart_rid)?;
    let xml = {
        let bytes = archive.extract_borrowed(path, total_extracted)?;
        String::from(core::str::from_utf8(bytes).ok()?)
    };
    let data = crate::chart::parse_chart_xml(&xml)?;

    let mut workbook = None;
    let mut keep = true;
    let ids = rel_ids(&xml);
    if !ids.is_empty() {
        let external = parse_external_data_rid(&xml);
        let mut chart_rel_entries: Vec<(String, String, String)> = Vec::new();
        if let Some(rb) = archive.extract_borrowed(&rels_path(path), total_extracted) {
            if let Ok(rs) = core::str::from_utf8(rb) {
                parse_rels_xml(rs, |id, target, ty| {
                    chart_rel_entries.push((String::from(id), String::from(ty), String::from(target)));
                });
            }
        }
        for &rid in &ids {
            let target = chart_rel_entries
                .iter()
                .find(|(id, _, _)| id == rid)
                .map(|(_, ty, t)| (ty.as_str(), t.as_str()));
            match target {
                Some((ty, t)) if external.as_deref() == Some(rid) && ty.ends_with("/package") => {
                    workbook =
                        archive.extract_owned(&resolve_relative_path(path, t), total_extracted);
                    keep &= workbook.is_some();
                }
                _ => keep = false,
            }
        }
    }
    let source = keep.then(|| crate::chart::ChartSource {
        xml,
        workbook,
        data: data.clone(),
    });
    Some(crate::chart::ChartElement {
        bounds,
        data,
        magic_key: None,
        source,
    })
}

// ============================================================================
// Streaming single-compressor ZIP writer + zero-temp-alloc PPTX exporter
// ============================================================================

struct ZipCdEntry {
    name: String,
    method: u16,
    crc: u32,
    csize: u32,
    usize_: u32,
    local_offset: u32,
}

struct PptxZipWriter {
    out: Vec<u8>,
    cd: Vec<ZipCdEntry>,
    comp: Box<CompressorOxide>,
    comp_buf: Vec<u8>,
    chunk_buf: [u8; 8192],
}

impl PptxZipWriter {
    fn with_capacity(cap: usize) -> Self {
        let mut comp = Box::<CompressorOxide>::default();
        // Fast level 1 raw deflate: strong ratio on repetitive OOXML XML while avoiding
        // deep hash-chain probing.
        comp.set_format_and_level(DataFormat::Raw, 1);
        Self {
            out: Vec::with_capacity(cap),
            cd: Vec::with_capacity(32),
            comp,
            comp_buf: Vec::with_capacity(16 * 1024),
            chunk_buf: [0u8; 8192],
        }
    }

    fn write_entry_raw(
        &mut self,
        name: &str,
        method: u16,
        crc: u32,
        usize_: usize,
        payload: &[u8],
    ) -> Result<()> {
        let local_offset = u32::try_from(self.out.len()).map_err(|_| Error::Io)?;
        let csize = u32::try_from(payload.len()).map_err(|_| Error::Io)?;
        let usize_u32 = u32::try_from(usize_).map_err(|_| Error::Io)?;
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len()).map_err(|_| Error::Io)?;

        // Local File Header (30 bytes + name + payload)
        self.out.reserve(30 + name_bytes.len() + payload.len());
        self.out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        self.out.extend_from_slice(&20u16.to_le_bytes()); // version needed: 2.0
        self.out.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 flag, exact sizes in LFH
        self.out.extend_from_slice(&method.to_le_bytes());
        self.out.extend_from_slice(&0u16.to_le_bytes()); // DOS time 00:00:00
        self.out.extend_from_slice(&0x0021u16.to_le_bytes()); // DOS date 1980-01-01
        self.out.extend_from_slice(&crc.to_le_bytes());
        self.out.extend_from_slice(&csize.to_le_bytes());
        self.out.extend_from_slice(&usize_u32.to_le_bytes());
        self.out.extend_from_slice(&name_len.to_le_bytes());
        self.out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        self.out.extend_from_slice(name_bytes);
        self.out.extend_from_slice(payload);

        self.cd.push(ZipCdEntry {
            name: String::from(name),
            method,
            crc,
            csize,
            usize_: usize_u32,
            local_offset,
        });
        Ok(())
    }

    fn add_deflated(&mut self, name: &str, data: &[u8]) -> Result<()> {
        let crc = crc32_ieee(data);
        // CompressorOxide::reset() zeroes ~160 KiB of LZ hash/dict tables per entry;
        // storing tiny XML parts (< 1024 B, e.g. `.rels` and short notes) avoids massive
        // per-part reset overhead on export AND enables zero-copy reads on import.
        if data.len() < 1024 {
            return self.write_entry_raw(name, 0, crc, data.len(), data);
        }
        self.comp.reset();
        self.comp_buf.clear();
        let mut rem = data;
        loop {
            let r = miniz_oxide::deflate::stream::deflate(
                &mut self.comp,
                rem,
                &mut self.chunk_buf,
                MZFlush::Finish,
            );
            rem = &rem[r.bytes_consumed..];
            if r.bytes_written > 0 {
                self.comp_buf
                    .extend_from_slice(&self.chunk_buf[..r.bytes_written]);
            }
            match r.status {
                Ok(MZStatus::StreamEnd) => break,
                Ok(_) | Err(MZError::Buf) => {}
                Err(_) => return Err(Error::Io),
            }
        }
        if self.comp_buf.len() < data.len() {
            let comp_len = self.comp_buf.len();
            let local_offset = u32::try_from(self.out.len()).map_err(|_| Error::Io)?;
            let csize = u32::try_from(comp_len).map_err(|_| Error::Io)?;
            let usize_u32 = u32::try_from(data.len()).map_err(|_| Error::Io)?;
            let name_bytes = name.as_bytes();
            let name_len = u16::try_from(name_bytes.len()).map_err(|_| Error::Io)?;

            self.out.reserve(30 + name_bytes.len() + comp_len);
            self.out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            self.out.extend_from_slice(&20u16.to_le_bytes());
            self.out.extend_from_slice(&0x0800u16.to_le_bytes());
            self.out.extend_from_slice(&8u16.to_le_bytes());
            self.out.extend_from_slice(&0u16.to_le_bytes());
            self.out.extend_from_slice(&0x0021u16.to_le_bytes());
            self.out.extend_from_slice(&crc.to_le_bytes());
            self.out.extend_from_slice(&csize.to_le_bytes());
            self.out.extend_from_slice(&usize_u32.to_le_bytes());
            self.out.extend_from_slice(&name_len.to_le_bytes());
            self.out.extend_from_slice(&0u16.to_le_bytes());
            self.out.extend_from_slice(name_bytes);
            self.out.extend_from_slice(&self.comp_buf);

            self.cd.push(ZipCdEntry {
                name: String::from(name),
                method: 8,
                crc,
                csize,
                usize_: usize_u32,
                local_offset,
            });
            Ok(())
        } else {
            self.write_entry_raw(name, 0, crc, data.len(), data)
        }
    }

    fn add_stored(&mut self, name: &str, data: &[u8]) -> Result<()> {
        let crc = crc32_ieee(data);
        self.write_entry_raw(name, 0, crc, data.len(), data)
    }

    fn finish(mut self) -> Result<Vec<u8>> {
        let cd_offset = u32::try_from(self.out.len()).map_err(|_| Error::Io)?;
        let count = u16::try_from(self.cd.len()).map_err(|_| Error::Io)?;
        let cd_est: usize = self.cd.iter().map(|e| 46 + e.name.len()).sum();
        self.out.reserve(cd_est + 22);

        for e in &self.cd {
            let name_bytes = e.name.as_bytes();
            let name_len = name_bytes.len() as u16;
            self.out.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            self.out.extend_from_slice(&0x0314u16.to_le_bytes()); // Unix, 2.0
            self.out.extend_from_slice(&20u16.to_le_bytes());
            self.out.extend_from_slice(&0x0800u16.to_le_bytes());
            self.out.extend_from_slice(&e.method.to_le_bytes());
            self.out.extend_from_slice(&0u16.to_le_bytes());
            self.out.extend_from_slice(&0x0021u16.to_le_bytes());
            self.out.extend_from_slice(&e.crc.to_le_bytes());
            self.out.extend_from_slice(&e.csize.to_le_bytes());
            self.out.extend_from_slice(&e.usize_.to_le_bytes());
            self.out.extend_from_slice(&name_len.to_le_bytes());
            self.out.extend_from_slice(&0u16.to_le_bytes()); // extra
            self.out.extend_from_slice(&0u16.to_le_bytes()); // comment
            self.out.extend_from_slice(&0u16.to_le_bytes()); // disk start
            self.out.extend_from_slice(&0u16.to_le_bytes()); // internal attr
            self.out
                .extend_from_slice(&((0o100644u32) << 16).to_le_bytes());
            self.out.extend_from_slice(&e.local_offset.to_le_bytes());
            self.out.extend_from_slice(name_bytes);
        }

        let cd_size = u32::try_from(self.out.len() - cd_offset as usize).map_err(|_| Error::Io)?;
        self.out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        self.out.extend_from_slice(&0u16.to_le_bytes());
        self.out.extend_from_slice(&0u16.to_le_bytes());
        self.out.extend_from_slice(&count.to_le_bytes());
        self.out.extend_from_slice(&count.to_le_bytes());
        self.out.extend_from_slice(&cd_size.to_le_bytes());
        self.out.extend_from_slice(&cd_offset.to_le_bytes());
        self.out.extend_from_slice(&0u16.to_le_bytes());
        Ok(self.out)
    }
}

#[inline]
fn push_hex_rgb(out: &mut String, c: Color) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let r = c.r();
    let g = c.g();
    let b = c.b();
    let buf = [
        HEX[(r >> 4) as usize],
        HEX[(r & 0xF) as usize],
        HEX[(g >> 4) as usize],
        HEX[(g & 0xF) as usize],
        HEX[(b >> 4) as usize],
        HEX[(b & 0xF) as usize],
    ];
    // SAFETY: `HEX` contains only ASCII bytes.
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_u64(out: &mut String, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut i = 20usize;
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_i64(out: &mut String, n: i64) {
    if n < 0 {
        out.push('-');
        push_u64(out, n.unsigned_abs());
    } else {
        push_u64(out, n as u64);
    }
}

#[inline]
fn push_escaped_xml(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut last = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let repl = match b {
            b'&' => "&amp;",
            b'<' => "&lt;",
            b'>' => "&gt;",
            b'"' => "&quot;",
            b'\'' => "&apos;",
            _ => continue,
        };
        if i > last {
            out.push_str(&s[last..i]);
        }
        out.push_str(repl);
        last = i + 1;
    }
    if last < bytes.len() {
        out.push_str(&s[last..]);
    }
}

fn textbox_contains_title(tb: &TextBox, title: &str) -> bool {
    if title.is_empty() {
        return true;
    }
    if tb.paragraphs.len() == 1 && tb.paragraphs[0].runs.len() == 1 {
        return tb.paragraphs[0].runs[0].text.contains(title);
    }
    tb.plain_text().contains(title)
}

/// Static slide master, blank layout, and notes master parts required by PowerPoint.
const MASTER_PARTS: &[(&str, &[u8])] = &[
    (
        "ppt/slideMasters/slideMaster1.xml",
        concat!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n",
            "<p:sldMaster xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\">",
            "<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree></p:cSld>",
            "<p:clrMap bg1=\"lt1\" tx1=\"dk1\" bg2=\"lt2\" tx2=\"dk2\" accent1=\"accent1\" accent2=\"accent2\" accent3=\"accent3\" accent4=\"accent4\" accent5=\"accent5\" accent6=\"accent6\" hlink=\"hlink\" folHlink=\"folHlink\"/>",
            "<p:sldLayoutIdLst><p:sldLayoutId id=\"2147483649\" r:id=\"rId1\"/></p:sldLayoutIdLst></p:sldMaster>"
        )
        .as_bytes(),
    ),
    (
        "ppt/slideMasters/_rels/slideMaster1.xml.rels",
        concat!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n",
            "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">",
            "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout\" Target=\"../slideLayouts/slideLayout1.xml\"/>",
            "<Relationship Id=\"rId2\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme\" Target=\"../theme/theme1.xml\"/>",
            "</Relationships>"
        )
        .as_bytes(),
    ),
    (
        "ppt/slideLayouts/slideLayout1.xml",
        concat!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n",
            "<p:sldLayout xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\" type=\"blank\" preserve=\"1\">",
            "<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree></p:cSld>",
            "<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>"
        )
        .as_bytes(),
    ),
    (
        "ppt/slideLayouts/_rels/slideLayout1.xml.rels",
        concat!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n",
            "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">",
            "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster\" Target=\"../slideMasters/slideMaster1.xml\"/>",
            "</Relationships>"
        )
        .as_bytes(),
    ),
    (
        "ppt/notesMasters/notesMaster1.xml",
        concat!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n",
            "<p:notesMaster xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\">",
            "<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree></p:cSld>",
            "<p:clrMap bg1=\"lt1\" tx1=\"dk1\" bg2=\"lt2\" tx2=\"dk2\" accent1=\"accent1\" accent2=\"accent2\" accent3=\"accent3\" accent4=\"accent4\" accent5=\"accent5\" accent6=\"accent6\" hlink=\"hlink\" folHlink=\"folHlink\"/>",
            "</p:notesMaster>"
        )
        .as_bytes(),
    ),
    (
        "ppt/notesMasters/_rels/notesMaster1.xml.rels",
        concat!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n",
            "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">",
            "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme\" Target=\"../theme/theme1.xml\"/>",
            "</Relationships>"
        )
        .as_bytes(),
    ),
];

/// Export deck to an OOXML `.pptx` container archive.
pub fn export_pptx(deck: &Deck) -> Result<Vec<u8>> {
    let (emu_w, emu_h) = deck.slide_emu.unwrap_or(match deck.aspect_ratio {
        AspectRatio::Ratio16x9 => (12192000, 6858000),
        AspectRatio::Ratio16x10 => (12192000, 7620000),
        AspectRatio::Ratio4x3 => (9144000, 6858000),
        AspectRatio::Custom { width, height } => {
            ((width * 9525.0) as u64, (height * 9525.0) as u64)
        }
    });
    let deck_w = deck.width();
    let deck_h = deck.height();
    let (fx, fy) = (emu_w as f32 / deck_w.max(1.0), emu_h as f32 / deck_h.max(1.0));
    let inv_px_per_pt = 100.0 / px_per_pt(emu_h as f32, deck_h);
    let sz_of = |px: f32| libm::roundf(px * inv_px_per_pt).clamp(100.0, 400_000.0) as u32;
    let frame = |b: &Rect| {
        (
            libm::roundf(b.x * fx) as i64,
            libm::roundf(b.y * fy) as i64,
            libm::roundf(b.w * fx).max(0.0) as i64,
            libm::roundf(b.h * fy).max(0.0) as i64,
        )
    };

    // Index media and charts in slide order (O(1) per-slide slicing during emission).
    struct MediaRef<'a> {
        slide_idx: usize,
        elem_idx: usize,
        num: usize,
        ext: &'static str,
        data: &'a [u8],
    }
    struct ChartRef {
        slide_idx: usize,
        elem_idx: usize,
        num: usize,
    }

    let mut media: Vec<MediaRef<'_>> = Vec::new();
    let mut charts: Vec<ChartRef> = Vec::new();
    let mut total_media_bytes = 0usize;
    let mut has_ext = [false; 5]; // png, jpeg, gif, bmp, bin
    let mut has_workbook = false;

    for (si, slide) in deck.slides.iter().enumerate() {
        for (ei, el) in slide.elements.iter().enumerate() {
            match el {
                SlideElement::Image(img) if !img.data.is_empty() => {
                    let ext = image_ext(&img.data);
                    match ext {
                        "png" => has_ext[0] = true,
                        "jpeg" => has_ext[1] = true,
                        "gif" => has_ext[2] = true,
                        "bmp" => has_ext[3] = true,
                        _ => has_ext[4] = true,
                    }
                    total_media_bytes += img.data.len();
                    media.push(MediaRef {
                        slide_idx: si,
                        elem_idx: ei,
                        num: media.len() + 1,
                        ext,
                        data: &img.data,
                    });
                }
                SlideElement::Chart(ch) => {
                    if ch.unchanged_source().is_some_and(|s| s.workbook.is_some()) {
                        has_workbook = true;
                    }
                    charts.push(ChartRef {
                        slide_idx: si,
                        elem_idx: ei,
                        num: charts.len() + 1,
                    });
                }
                _ => {}
            }
        }
    }

    let slide_count = deck.slide_count();
    let mut zip = PptxZipWriter::with_capacity(16_384 + slide_count * 1024 + total_media_bytes);
    let mut xml = String::with_capacity(4096);
    let mut path_buf = String::with_capacity(64);

    // 1. [Content_Types].xml
    xml.push_str(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
        <Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\n\
        <Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\n\
        <Default Extension=\"xml\" ContentType=\"application/xml\"/>\n\
        <Override PartName=\"/ppt/presentation.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml\"/>\n\
        <Override PartName=\"/ppt/theme/theme1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.theme+xml\"/>\n\
        <Override PartName=\"/ppt/slideMasters/slideMaster1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml\"/>\n\
        <Override PartName=\"/ppt/slideLayouts/slideLayout1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml\"/>\n\
        <Override PartName=\"/ppt/notesMasters/notesMaster1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml\"/>\n",
    );
    for i in 1..=slide_count {
        xml.push_str("<Override PartName=\"/ppt/slides/slide");
        push_u64(&mut xml, i as u64);
        xml.push_str(".xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slide+xml\"/>\n<Override PartName=\"/ppt/notesSlides/notesSlide");
        push_u64(&mut xml, i as u64);
        xml.push_str(".xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml\"/>\n");
    }
    for ch in &charts {
        xml.push_str("<Override PartName=\"/ppt/charts/chart");
        push_u64(&mut xml, ch.num as u64);
        xml.push_str(".xml\" ContentType=\"application/vnd.openxmlformats-officedocument.drawingml.chart+xml\"/>\n");
    }
    const EXT_CT: [(&str, &str); 5] = [
        ("png", "image/png"),
        ("jpeg", "image/jpeg"),
        ("gif", "image/gif"),
        ("bmp", "image/bmp"),
        ("bin", "application/octet-stream"),
    ];
    for (idx, &(ext, ct)) in EXT_CT.iter().enumerate() {
        if has_ext[idx] {
            xml.push_str("<Default Extension=\"");
            xml.push_str(ext);
            xml.push_str("\" ContentType=\"");
            xml.push_str(ct);
            xml.push_str("\"/>\n");
        }
    }
    if has_workbook {
        xml.push_str("<Default Extension=\"xlsx\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet\"/>\n");
    }
    xml.push_str("</Types>");
    zip.add_deflated("[Content_Types].xml", xml.as_bytes())?;

    // 2. _rels/.rels
    const ROOT_RELS: &[u8] = b"<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"ppt/presentation.xml\"/>\n</Relationships>";
    zip.add_deflated("_rels/.rels", ROOT_RELS)?;

    // 3. ppt/presentation.xml
    xml.clear();
    xml.push_str(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
        <p:presentation xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\">\n\
        <p:sldMasterIdLst><p:sldMasterId id=\"2147483648\" r:id=\"rIdM\"/></p:sldMasterIdLst>\n\
        <p:notesMasterIdLst><p:notesMasterId r:id=\"rIdN\"/></p:notesMasterIdLst>\n\
        <p:sldIdLst>\n",
    );
    for i in 1..=slide_count {
        xml.push_str("<p:sldId id=\"");
        push_u64(&mut xml, (255 + i) as u64);
        xml.push_str("\" r:id=\"rId");
        push_u64(&mut xml, i as u64);
        xml.push_str("\"/>\n");
    }
    xml.push_str("</p:sldIdLst>\n<p:sldSz cx=\"");
    push_u64(&mut xml, emu_w);
    xml.push_str("\" cy=\"");
    push_u64(&mut xml, emu_h);
    xml.push_str("\"/>\n<p:notesSz cx=\"");
    push_u64(&mut xml, emu_h);
    xml.push_str("\" cy=\"");
    push_u64(&mut xml, emu_w);
    xml.push_str("\"/>\n</p:presentation>");
    zip.add_deflated("ppt/presentation.xml", xml.as_bytes())?;

    // 4. Static master / layout / notesMaster parts (0 heap allocs)
    for &(path, bytes) in MASTER_PARTS {
        zip.add_deflated(path, bytes)?;
    }

    // 4b. ppt/_rels/presentation.xml.rels
    xml.clear();
    xml.push_str(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
        <Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n",
    );
    for i in 1..=slide_count {
        xml.push_str("<Relationship Id=\"rId");
        push_u64(&mut xml, i as u64);
        xml.push_str("\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide\" Target=\"slides/slide");
        push_u64(&mut xml, i as u64);
        xml.push_str(".xml\"/>\n");
    }
    xml.push_str("<Relationship Id=\"rId");
    push_u64(&mut xml, (slide_count + 1) as u64);
    xml.push_str(
        "\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme\" Target=\"theme/theme1.xml\"/>\n\
        <Relationship Id=\"rIdM\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster\" Target=\"slideMasters/slideMaster1.xml\"/>\n\
        <Relationship Id=\"rIdN\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster\" Target=\"notesMasters/notesMaster1.xml\"/>\n\
        </Relationships>",
    );
    zip.add_deflated("ppt/_rels/presentation.xml.rels", xml.as_bytes())?;

    // 5. ppt/theme/theme1.xml (properly XML-escaping theme name)
    let pal = &deck.theme.palette;
    xml.clear();
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<a:theme xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" name=\"");
    push_escaped_xml(&mut xml, &deck.theme.name);
    xml.push_str("\">\n<a:themeElements><a:clrScheme name=\"Burlesque\">\n<a:dk1><a:srgbClr val=\"");
    push_hex_rgb(&mut xml, pal.foreground);
    xml.push_str("\"/></a:dk1>\n<a:lt1><a:srgbClr val=\"");
    push_hex_rgb(&mut xml, pal.background);
    xml.push_str("\"/></a:lt1>\n<a:accent1><a:srgbClr val=\"");
    push_hex_rgb(&mut xml, pal.primary_accent);
    xml.push_str("\"/></a:accent1>\n<a:accent2><a:srgbClr val=\"");
    push_hex_rgb(&mut xml, pal.secondary_accent);
    xml.push_str("\"/></a:accent2>\n</a:clrScheme></a:themeElements></a:theme>");
    zip.add_deflated("ppt/theme/theme1.xml", xml.as_bytes())?;

    // 6. Slides & notes (reusing `xml` and `path_buf` across all slides!)
    let mut media_cursor = 0usize;
    let mut chart_cursor = 0usize;

    for (i, slide) in deck.slides.iter().enumerate() {
        let slide_num = (i + 1) as u64;
        let media_start = media_cursor;
        while media_cursor < media.len() && media[media_cursor].slide_idx == i {
            media_cursor += 1;
        }
        let slide_media = &media[media_start..media_cursor];

        let chart_start = chart_cursor;
        while chart_cursor < charts.len() && charts[chart_cursor].slide_idx == i {
            chart_cursor += 1;
        }
        let slide_charts = &charts[chart_start..chart_cursor];

        let mut sm_pos = 0usize;
        let mut sc_pos = 0usize;

        xml.clear();
        xml.push_str(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
            <p:sld xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\">\n\
            <p:cSld><p:spTree>\n\
            <p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>\n\
            <p:grpSpPr><a:xfrm><a:off x=\"0\" y=\"0\"/><a:ext cx=\"0\" cy=\"0\"/></a:xfrm></p:grpSpPr>\n",
        );

        let mut sp_id = 2u64;

        let title_in_elements = !slide.title.is_empty()
            && slide.elements.iter().any(|el| {
                if let SlideElement::TextBox(tb) = el {
                    textbox_contains_title(tb, &slide.title)
                } else {
                    false
                }
            });
        if !slide.title.is_empty() && !title_in_elements {
            let (off_x, off_y, ext_x, ext_y) = frame(&Rect::new(80.0, 60.0, deck_w - 160.0, 120.0));
            xml.push_str("<p:sp><p:nvSpPr><p:cNvPr id=\"");
            push_u64(&mut xml, sp_id);
            xml.push_str("\" name=\"Title ");
            push_u64(&mut xml, sp_id);
            xml.push_str("\"/><p:cNvSpPr><a:spLocks noGrp=\"1\"/></p:cNvSpPr><p:nvPr><p:ph type=\"title\"/></p:nvPr></p:nvSpPr>\n<p:spPr><a:xfrm><a:off x=\"");
            push_i64(&mut xml, off_x);
            xml.push_str("\" y=\"");
            push_i64(&mut xml, off_y);
            xml.push_str("\"/><a:ext cx=\"");
            push_i64(&mut xml, ext_x);
            xml.push_str("\" cy=\"");
            push_i64(&mut xml, ext_y);
            xml.push_str("\"/></a:xfrm></p:spPr>\n<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:pPr algn=\"ctr\"/><a:r><a:rPr sz=\"4400\" b=\"1\"><a:solidFill><a:srgbClr val=\"");
            push_hex_rgb(&mut xml, pal.foreground);
            xml.push_str("\"/></a:solidFill></a:rPr><a:t>");
            push_escaped_xml(&mut xml, &slide.title);
            xml.push_str("</a:t></a:r></a:p></p:txBody></p:sp>\n");
            sp_id += 1;
        }

        for (ei, elem) in slide.elements.iter().enumerate() {
            match elem {
                SlideElement::Image(img) => {
                    if img.data.is_empty() {
                        continue;
                    }
                    let m = &slide_media[sm_pos];
                    debug_assert_eq!(m.elem_idx, ei);
                    sm_pos += 1;
                    let (off_x, off_y, ext_x, ext_y) = frame(&img.bounds);
                    xml.push_str("<p:pic><p:nvPicPr><p:cNvPr id=\"");
                    push_u64(&mut xml, sp_id);
                    xml.push_str("\" name=\"Picture ");
                    push_u64(&mut xml, sp_id);
                    xml.push_str("\"/><p:cNvPicPr><a:picLocks noChangeAspect=\"1\"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>\n<p:blipFill><a:blip r:embed=\"rIdImg");
                    push_u64(&mut xml, m.num as u64);
                    xml.push_str("\"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>\n<p:spPr><a:xfrm><a:off x=\"");
                    push_i64(&mut xml, off_x);
                    xml.push_str("\" y=\"");
                    push_i64(&mut xml, off_y);
                    xml.push_str("\"/><a:ext cx=\"");
                    push_i64(&mut xml, ext_x);
                    xml.push_str("\" cy=\"");
                    push_i64(&mut xml, ext_y);
                    xml.push_str("\"/></a:xfrm><a:prstGeom prst=\"rect\"><a:avLst/></a:prstGeom></p:spPr></p:pic>\n");
                    sp_id += 1;
                }
                SlideElement::Chart(ch) => {
                    let c = &slide_charts[sc_pos];
                    debug_assert_eq!(c.elem_idx, ei);
                    sc_pos += 1;
                    let (off_x, off_y, ext_x, ext_y) = frame(&ch.bounds);
                    xml.push_str("<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id=\"");
                    push_u64(&mut xml, sp_id);
                    xml.push_str("\" name=\"Chart ");
                    push_u64(&mut xml, sp_id);
                    xml.push_str("\"/><p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>\n<p:xfrm><a:off x=\"");
                    push_i64(&mut xml, off_x);
                    xml.push_str("\" y=\"");
                    push_i64(&mut xml, off_y);
                    xml.push_str("\"/><a:ext cx=\"");
                    push_i64(&mut xml, ext_x);
                    xml.push_str("\" cy=\"");
                    push_i64(&mut xml, ext_y);
                    xml.push_str("\"/></p:xfrm>\n<a:graphic><a:graphicData uri=\"http://schemas.openxmlformats.org/drawingml/2006/chart\"><c:chart xmlns:c=\"http://schemas.openxmlformats.org/drawingml/2006/chart\" r:id=\"rIdCh");
                    push_u64(&mut xml, c.num as u64);
                    xml.push_str("\"/></a:graphicData></a:graphic></p:graphicFrame>\n");
                    sp_id += 1;
                }
                SlideElement::TextBox(tb) => {
                    let (off_x, off_y, ext_x, ext_y) = frame(&tb.bounds);
                    xml.push_str("<p:sp><p:nvSpPr><p:cNvPr id=\"");
                    push_u64(&mut xml, sp_id);
                    xml.push_str("\" name=\"TextBox ");
                    push_u64(&mut xml, sp_id);
                    xml.push_str("\"/><p:cNvSpPr txBox=\"1\"/><p:nvPr/></p:nvSpPr>\n<p:spPr><a:xfrm><a:off x=\"");
                    push_i64(&mut xml, off_x);
                    xml.push_str("\" y=\"");
                    push_i64(&mut xml, off_y);
                    xml.push_str("\"/><a:ext cx=\"");
                    push_i64(&mut xml, ext_x);
                    xml.push_str("\" cy=\"");
                    push_i64(&mut xml, ext_y);
                    xml.push_str("\"/></a:xfrm></p:spPr>\n<p:txBody><a:bodyPr/><a:lstStyle/>\n");
                    sp_id += 1;

                    for p in &tb.paragraphs {
                        xml.push_str("<a:p><a:pPr");
                        if p.bullet_level > 0 {
                            xml.push_str(" lvl=\"");
                            push_u64(&mut xml, p.bullet_level.saturating_sub(1) as u64);
                            xml.push('"');
                        }
                        match p.alignment {
                            TextAlign::Center => xml.push_str(" algn=\"ctr\""),
                            TextAlign::Right => xml.push_str(" algn=\"r\""),
                            TextAlign::Justify => xml.push_str(" algn=\"just\""),
                            TextAlign::Left => {}
                        }
                        xml.push_str("/>");
                        for r in &p.runs {
                            xml.push_str("<a:r><a:rPr sz=\"");
                            push_u64(&mut xml, sz_of(r.font_size) as u64);
                            xml.push('"');
                            if r.bold {
                                xml.push_str(" b=\"1\"");
                            }
                            if r.italic {
                                xml.push_str(" i=\"1\"");
                            }
                            xml.push('>');
                            if let Some(c) = r.color {
                                xml.push_str("<a:solidFill><a:srgbClr val=\"");
                                push_hex_rgb(&mut xml, c);
                                xml.push_str("\"/></a:solidFill>");
                            }
                            xml.push_str("</a:rPr><a:t>");
                            push_escaped_xml(&mut xml, &r.text);
                            xml.push_str("</a:t></a:r>");
                        }
                        xml.push_str("</a:p>\n");
                    }
                    xml.push_str("</p:txBody></p:sp>\n");
                }
                SlideElement::Shape(s) => {
                    let (off_x, off_y, ext_x, ext_y) = frame(&s.bounds);
                    if matches!(s.kind, ShapeKind::Line) {
                        xml.push_str("<p:cxnSp><p:nvCxnSpPr><p:cNvPr id=\"");
                        push_u64(&mut xml, sp_id);
                        xml.push_str("\" name=\"Connector ");
                        push_u64(&mut xml, sp_id);
                        xml.push_str("\"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>\n<p:spPr><a:xfrm><a:off x=\"");
                        push_i64(&mut xml, off_x);
                        xml.push_str("\" y=\"");
                        push_i64(&mut xml, off_y);
                        xml.push_str("\"/><a:ext cx=\"");
                        push_i64(&mut xml, ext_x);
                        xml.push_str("\" cy=\"");
                        push_i64(&mut xml, ext_y);
                        xml.push_str("\"/></a:xfrm><a:prstGeom prst=\"line\"><a:avLst/></a:prstGeom>");
                        if let Some(st) = s.stroke {
                            xml.push_str("<a:ln w=\"");
                            push_u64(&mut xml, libm::roundf(st.width * fx).max(0.0) as u64);
                            xml.push_str("\"><a:solidFill><a:srgbClr val=\"");
                            push_hex_rgb(&mut xml, st.color);
                            xml.push_str("\"/></a:solidFill></a:ln>");
                        }
                        xml.push_str("</p:spPr>\n</p:cxnSp>\n");
                    } else {
                        let prst = match s.kind {
                            ShapeKind::RoundedRect { .. } => "roundRect",
                            ShapeKind::Ellipse => "ellipse",
                            ShapeKind::Arrow => "rightArrow",
                            _ => "rect",
                        };
                        xml.push_str("<p:sp><p:nvSpPr><p:cNvPr id=\"");
                        push_u64(&mut xml, sp_id);
                        xml.push_str("\" name=\"Shape ");
                        push_u64(&mut xml, sp_id);
                        xml.push_str("\"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>\n<p:spPr><a:xfrm><a:off x=\"");
                        push_i64(&mut xml, off_x);
                        xml.push_str("\" y=\"");
                        push_i64(&mut xml, off_y);
                        xml.push_str("\"/><a:ext cx=\"");
                        push_i64(&mut xml, ext_x);
                        xml.push_str("\" cy=\"");
                        push_i64(&mut xml, ext_y);
                        xml.push_str("\"/></a:xfrm><a:prstGeom prst=\"");
                        xml.push_str(prst);
                        xml.push_str("\"><a:avLst/></a:prstGeom>");
                        if let Some(fill) = s.fill {
                            xml.push_str("<a:solidFill><a:srgbClr val=\"");
                            push_hex_rgb(&mut xml, fill);
                            xml.push_str("\"/></a:solidFill>");
                        }
                        if let Some(st) = s.stroke {
                            xml.push_str("<a:ln w=\"");
                            push_u64(&mut xml, libm::roundf(st.width * fx).max(0.0) as u64);
                            xml.push_str("\"><a:solidFill><a:srgbClr val=\"");
                            push_hex_rgb(&mut xml, st.color);
                            xml.push_str("\"/></a:solidFill></a:ln>");
                        }
                        xml.push_str("</p:spPr>\n</p:sp>\n");
                    }
                    sp_id += 1;
                }
                SlideElement::Table(t) => {
                    let (off_x, off_y, ext_x, ext_y) = frame(&t.bounds);
                    xml.push_str("<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id=\"");
                    push_u64(&mut xml, sp_id);
                    xml.push_str("\" name=\"Table ");
                    push_u64(&mut xml, sp_id);
                    xml.push_str("\"/><p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>\n<p:xfrm><a:off x=\"");
                    push_i64(&mut xml, off_x);
                    xml.push_str("\" y=\"");
                    push_i64(&mut xml, off_y);
                    xml.push_str("\"/><a:ext cx=\"");
                    push_i64(&mut xml, ext_x);
                    xml.push_str("\" cy=\"");
                    push_i64(&mut xml, ext_y);
                    xml.push_str("\"/></p:xfrm>\n<a:graphic><a:graphicData uri=\"http://schemas.openxmlformats.org/drawingml/2006/table\">\n<a:tbl><a:tblPr/><a:tblGrid>");
                    sp_id += 1;

                    let col_w = (ext_x / t.cols.max(1) as i64).max(1000);
                    for _ in 0..t.cols {
                        xml.push_str("<a:gridCol w=\"");
                        push_i64(&mut xml, col_w);
                        xml.push_str("\"/>");
                    }
                    xml.push_str("</a:tblGrid>\n");

                    for row in &t.cells {
                        xml.push_str("<a:tr h=\"370840\">");
                        for cell in row {
                            if cell.bold {
                                xml.push_str("<a:tc><a:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr b=\"1\"><a:solidFill><a:srgbClr val=\"FFFFFF\"/></a:solidFill></a:rPr><a:t>");
                            } else {
                                xml.push_str("<a:tc><a:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr><a:solidFill><a:srgbClr val=\"FFFFFF\"/></a:solidFill></a:rPr><a:t>");
                            }
                            push_escaped_xml(&mut xml, &cell.text);
                            xml.push_str("</a:t></a:r></a:p></a:txBody></a:tc>");
                        }
                        xml.push_str("</a:tr>\n");
                    }
                    xml.push_str("</a:tbl></a:graphicData></a:graphic></p:graphicFrame>\n");
                }
                _ => {}
            }
        }

        xml.push_str("</p:spTree></p:cSld>\n");
        match slide.transition {
            Transition::Dissolve => xml.push_str("<p:transition><p:dissolve/></p:transition>\n"),
            Transition::PushLeft => {
                xml.push_str("<p:transition><p:push dir=\"l\"/></p:transition>\n")
            }
            Transition::PushRight => {
                xml.push_str("<p:transition><p:push dir=\"r\"/></p:transition>\n")
            }
            Transition::WipeRight => {
                xml.push_str("<p:transition><p:wipe dir=\"r\"/></p:transition>\n")
            }
            Transition::ZoomIn => xml.push_str("<p:transition><p:zoom/></p:transition>\n"),
            Transition::Fade => xml.push_str("<p:transition><p:fade/></p:transition>\n"),
            _ => {}
        }
        xml.push_str("</p:sld>");

        path_buf.clear();
        let _ = write!(&mut path_buf, "ppt/slides/slide{slide_num}.xml");
        zip.add_deflated(&path_buf, xml.as_bytes())?;

        // Slide rels
        xml.clear();
        xml.push_str(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
            <Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n\
            <Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide\" Target=\"../notesSlides/notesSlide",
        );
        push_u64(&mut xml, slide_num);
        xml.push_str(
            ".xml\"/>\n\
            <Relationship Id=\"rIdL\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout\" Target=\"../slideLayouts/slideLayout1.xml\"/>\n",
        );
        for m in slide_media {
            xml.push_str("<Relationship Id=\"rIdImg");
            push_u64(&mut xml, m.num as u64);
            xml.push_str("\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/image\" Target=\"../media/image");
            push_u64(&mut xml, m.num as u64);
            xml.push('.');
            xml.push_str(m.ext);
            xml.push_str("\"/>\n");
        }
        for c in slide_charts {
            xml.push_str("<Relationship Id=\"rIdCh");
            push_u64(&mut xml, c.num as u64);
            xml.push_str("\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart\" Target=\"../charts/chart");
            push_u64(&mut xml, c.num as u64);
            xml.push_str(".xml\"/>\n");
        }
        xml.push_str("</Relationships>");
        path_buf.clear();
        let _ = write!(&mut path_buf, "ppt/slides/_rels/slide{slide_num}.xml.rels");
        zip.add_deflated(&path_buf, xml.as_bytes())?;

        // notesSlide{i}.xml.rels
        xml.clear();
        xml.push_str(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
            <Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n\
            <Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster\" Target=\"../notesMasters/notesMaster1.xml\"/>\n\
            <Relationship Id=\"rId2\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide\" Target=\"../slides/slide",
        );
        push_u64(&mut xml, slide_num);
        xml.push_str(".xml\"/>\n</Relationships>");
        path_buf.clear();
        let _ = write!(
            &mut path_buf,
            "ppt/notesSlides/_rels/notesSlide{slide_num}.xml.rels"
        );
        zip.add_deflated(&path_buf, xml.as_bytes())?;

        // notesSlide{i}.xml
        xml.clear();
        xml.push_str(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
            <p:notes xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\">\n\
            <p:cSld><p:spTree>\n\
            <p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>\n\
            <p:sp><p:nvSpPr><p:cNvPr id=\"2\" name=\"Notes\"/><p:cNvSpPr><a:spLocks noGrp=\"1\"/></p:cNvSpPr><p:nvPr><p:ph type=\"body\" idx=\"1\"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>",
        );
        for line in slide.notes().split('\n') {
            xml.push_str("<a:p><a:r><a:t>");
            push_escaped_xml(&mut xml, line);
            xml.push_str("</a:t></a:r></a:p>");
        }
        xml.push_str("</p:txBody></p:sp>\n</p:spTree></p:cSld>\n</p:notes>");
        path_buf.clear();
        let _ = write!(&mut path_buf, "ppt/notesSlides/notesSlide{slide_num}.xml");
        zip.add_deflated(&path_buf, xml.as_bytes())?;
    }

    // Chart parts (zero-copy when unchanged source)
    let accents = (pal.primary_accent, pal.secondary_accent);
    for ch_ref in &charts {
        let SlideElement::Chart(ch) = &deck.slides[ch_ref.slide_idx].elements[ch_ref.elem_idx]
        else {
            continue;
        };
        let n = ch_ref.num;
        let (chart_xml_cow, workbook): (Cow<'_, str>, Option<&[u8]>) = match ch.unchanged_source() {
            Some(src) => (Cow::Borrowed(&src.xml), src.workbook.as_deref()),
            None => (Cow::Owned(crate::chart::chart_xml(&ch.data, accents)), None),
        };
        if let Some(book) = workbook {
            let rid = rel_ids(&chart_xml_cow).into_iter().next().unwrap_or("rId1");
            xml.clear();
            xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\"><Relationship Id=\"");
            push_escaped_xml(&mut xml, rid);
            xml.push_str("\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/package\" Target=\"../embeddings/Workbook");
            push_u64(&mut xml, n as u64);
            xml.push_str(".xlsx\"/></Relationships>");
            path_buf.clear();
            let _ = write!(&mut path_buf, "ppt/charts/_rels/chart{n}.xml.rels");
            zip.add_deflated(&path_buf, xml.as_bytes())?;

            path_buf.clear();
            let _ = write!(&mut path_buf, "ppt/embeddings/Workbook{n}.xlsx");
            // XLSX is already a compressed ZIP container; store without redundant deflate.
            zip.add_stored(&path_buf, book)?;
        }
        path_buf.clear();
        let _ = write!(&mut path_buf, "ppt/charts/chart{n}.xml");
        zip.add_deflated(&path_buf, chart_xml_cow.as_bytes())?;
    }

    // Media parts (already compressed PNG/JPEG/GIF stored directly; BMP/bin deflated)
    for m in &media {
        path_buf.clear();
        let _ = write!(&mut path_buf, "ppt/media/image{}.{}", m.num, m.ext);
        if matches!(m.ext, "png" | "jpeg" | "gif") {
            zip.add_stored(&path_buf, m.data)?;
        } else {
            zip.add_deflated(&path_buf, m.data)?;
        }
    }

    zip.finish()
}

/// The picture's file kind from its first bytes.
fn image_ext(data: &[u8]) -> &'static str {
    if data.starts_with(b"\x89PNG") {
        "png"
    } else if data.starts_with(&[0xFF, 0xD8]) {
        "jpeg"
    } else if data.starts_with(b"GIF8") {
        "gif"
    } else if data.starts_with(b"BM") {
        "bmp"
    } else {
        "bin"
    }
}

/// What [`roundtrip_selftest`] found: counts after the round trip and the furthest any
/// element moved (deck pixels).
#[derive(Clone, Debug, PartialEq)]
pub struct RoundtripReport {
    pub slides: usize,
    pub text_boxes: usize,
    pub shapes: usize,
    pub lines: usize,
    pub tables: usize,
    pub pictures: usize,
    pub notes: usize,
    pub moved_px: f32,
    pub bytes: usize,
    pub charts: usize,
}

/// A 2x2 RGB PNG for the self test's picture.
const SELFTEST_PNG: [u8; 71] = [
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
    0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x02, 0x00, 0x00, 0x00, 0xfd,
    0xd4, 0x9a, 0x73, 0x00, 0x00, 0x00, 0x0e, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8,
    0xcf, 0xc0, 0xc0, 0x00, 0xc3, 0x00, 0x17, 0xf5, 0x02, 0xfe, 0x7e, 0x5e, 0xb2, 0x98, 0x00,
    0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];

/// Builds a two-slide deck with every kind of element Burlesque writes to PowerPoint,
/// saves it as .pptx, opens that again and checks nothing was lost or moved. Burlesque
/// runs it for `--pptx-selftest` (the x17 check of megawave 6 P10).
pub fn roundtrip_selftest() -> core::result::Result<RoundtripReport, String> {
    let mut deck = Deck::new(AspectRatio::Ratio16x9);
    {
        let s = deck.add_slide(SlideLayout::Blank);
        s.elements.clear();
        let mut tb = TextBox::new(Rect::new(120.0, 90.0, 900.0, 160.0));
        let mut p = Paragraph::new();
        p.alignment = TextAlign::Center;
        p.push_run(TextRun::plain("Round trip", 48.0).bold());
        p.push_run(
            TextRun::plain(" in italic", 32.0)
                .italic()
                .with_color(Color::rgb(0x92, 0xD0, 0x50)),
        );
        tb.paragraphs.push(p);
        s.add_element(SlideElement::TextBox(tb));
        s.add_element(SlideElement::Shape(Shape {
            kind: ShapeKind::Ellipse,
            bounds: Rect::new(1200.0, 300.0, 240.0, 240.0),
            fill: Some(Color::rgb(200, 30, 90)),
            stroke: None,
            magic_key: None,
        }));
        s.add_element(SlideElement::Shape(Shape {
            kind: ShapeKind::Line,
            bounds: Rect::new(100.0, 700.0, 800.0, 0.0),
            fill: None,
            stroke: Some(StrokeStyle {
                color: Color::BLACK,
                width: 4.0,
            }),
            magic_key: None,
        }));
        s.add_element(SlideElement::Image(ImageElement::new(
            Rect::new(1300.0, 700.0, 200.0, 200.0),
            SELFTEST_PNG.to_vec(),
            FitMode::Contain,
        )));
        s.set_speaker_notes("First notes");
    }
    {
        let s = deck.add_slide(SlideLayout::Blank);
        s.elements.clear();
        let mut t = TableElement::new(Rect::new(200.0, 200.0, 1200.0, 400.0), 2, 3);
        for (r, row) in t.cells.iter_mut().enumerate() {
            for (c, cell) in row.iter_mut().enumerate() {
                cell.text = format!("r{r}c{c}");
            }
        }
        s.add_element(SlideElement::Table(t));
        let mut sales = crate::chart::ChartSeries::new("Sales", alloc::vec![8.2, 3.2, 1.4, 1.2]);
        sales.color = Some(Color::rgb(0x1F, 0x77, 0xB4));
        let mut costs = crate::chart::ChartSeries::new("Costs", alloc::vec![4.0, 2.5, 1.0, 0.5]);
        costs.color = Some(Color::rgb(0xD6, 0x27, 0x28));
        let cats = ["Q1", "Q2", "Q3", "Q4"]
            .iter()
            .map(|c| String::from(*c))
            .collect();
        let mut chart = crate::chart::ChartElement::new(
            Rect::new(200.0, 640.0, 900.0, 380.0),
            crate::chart::ChartKind::Column,
            cats,
            alloc::vec![sales, costs],
        );
        chart.data.title = Some(String::from("Quarter"));
        s.add_element(SlideElement::Chart(chart));
        s.set_speaker_notes("Second notes");
    }
    let bytes = deck.export_pptx().map_err(|e| format!("save: {e:?}"))?;
    let back = Deck::open_pptx(&bytes).map_err(|e| format!("open: {e:?}"))?;
    let mut r = RoundtripReport {
        slides: back.slide_count(),
        text_boxes: 0,
        shapes: 0,
        lines: 0,
        tables: 0,
        pictures: 0,
        notes: 0,
        moved_px: 0.0,
        bytes: bytes.len(),
        charts: 0,
    };
    if back.slide_count() != 2 {
        return Err(format!("{} slides came back, not 2", back.slide_count()));
    }
    for (a, b) in deck.slides.iter().zip(&back.slides) {
        if !b.notes().is_empty() {
            r.notes += 1;
        }
        if a.notes() != b.notes() {
            return Err(format!("notes {:?} came back as {:?}", a.notes(), b.notes()));
        }
        for ea in &a.elements {
            let kind = core::mem::discriminant(ea);
            let Some(eb) = b.elements.iter().find(|e| {
                core::mem::discriminant(*e) == kind
                    && match (ea, e) {
                        (SlideElement::Shape(x), SlideElement::Shape(y)) => {
                            core::mem::discriminant(&x.kind) == core::mem::discriminant(&y.kind)
                        }
                        _ => true,
                    }
            }) else {
                return Err(format!("an element was lost: {:?}", kind));
            };
            let (pa, pb) = (ea.bounds(), eb.bounds());
            let d = libm::fabsf(pa.x - pb.x)
                .max(libm::fabsf(pa.y - pb.y))
                .max(libm::fabsf(pa.w - pb.w))
                .max(libm::fabsf(pa.h - pb.h));
            r.moved_px = r.moved_px.max(d);
            match eb {
                SlideElement::TextBox(t) => {
                    r.text_boxes += 1;
                    let runs: Vec<&TextRun> =
                        t.paragraphs.iter().flat_map(|p| p.runs.iter()).collect();
                    let ok = runs.len() == 2
                        && runs[0].bold
                        && runs[1].italic
                        && runs[1].color == Some(Color::rgb(0x92, 0xD0, 0x50))
                        && libm::fabsf(runs[0].font_size - 48.0) < 0.5
                        && t.paragraphs[0].alignment == TextAlign::Center;
                    if !ok {
                        return Err(String::from("text formatting changed"));
                    }
                }
                SlideElement::Shape(s) if matches!(s.kind, ShapeKind::Line) => r.lines += 1,
                SlideElement::Shape(_) => r.shapes += 1,
                SlideElement::Table(t) => {
                    r.tables += 1;
                    if t.cells[1][2].text != "r1c2" {
                        return Err(String::from("table text changed"));
                    }
                }
                SlideElement::Image(i) => {
                    r.pictures += 1;
                    if i.data != SELFTEST_PNG {
                        return Err(String::from("picture bytes changed"));
                    }
                }
                SlideElement::Chart(c) => {
                    r.charts += 1;
                    let SlideElement::Chart(was) = ea else {
                        return Err(String::from("chart kind changed"));
                    };
                    if c.data != was.data {
                        return Err(String::from("chart numbers changed"));
                    }
                }
                _ => {}
            }
        }
    }
    if r.moved_px > 1.0 {
        return Err(format!("an element moved {:.1} px", r.moved_px));
    }
    Ok(r)
}

#[cfg(test)]
mod roundtrip_tests {
    use super::*;

    #[test]
    fn selftest_keeps_everything_in_place() {
        let r = roundtrip_selftest().unwrap();
        assert_eq!(
            (
                r.slides,
                r.text_boxes,
                r.shapes,
                r.lines,
                r.tables,
                r.pictures,
                r.notes,
                r.charts
            ),
            (2, 1, 1, 1, 1, 1, 2, 1),
            "{r:?}"
        );
    }

    /// The deck PowerPoint itself makes: a master and a layout listed in the
    /// presentation's relationships before the slides, slides listed out of file order,
    /// and a title placeholder whose position is only in the layout.
    #[test]
    fn slide_order_masters_and_placeholders_from_the_layout() {
        let ns = "xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\"";
        let rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
        let slide = |text: &str| format!("<p:sld {ns}><p:cSld><p:spTree><p:sp><p:nvSpPr><p:cNvPr id=\"2\" name=\"T\"/><p:cNvSpPr/><p:nvPr><p:ph type=\"title\"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:p><a:r><a:t>{text}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>");
        let files: Vec<(&str, String)> = alloc::vec![
            ("ppt/presentation.xml", format!("<p:presentation {ns}><p:sldMasterIdLst><p:sldMasterId id=\"2147483648\" r:id=\"rId1\"/></p:sldMasterIdLst><p:sldIdLst><p:sldId id=\"256\" r:id=\"rId3\"/><p:sldId id=\"257\" r:id=\"rId2\"/></p:sldIdLst><p:sldSz cx=\"9144000\" cy=\"6858000\"/></p:presentation>")),
            ("ppt/_rels/presentation.xml.rels", format!("<Relationships><Relationship Id=\"rId1\" Type=\"{rel}/slideMaster\" Target=\"slideMasters/slideMaster1.xml\"/><Relationship Id=\"rId2\" Type=\"{rel}/slide\" Target=\"slides/slide1.xml\"/><Relationship Id=\"rId3\" Type=\"{rel}/slide\" Target=\"slides/slide2.xml\"/></Relationships>")),
            ("ppt/slides/slide1.xml", slide("Second")),
            ("ppt/slides/slide2.xml", slide("First")),
            ("ppt/slides/_rels/slide1.xml.rels", format!("<Relationships><Relationship Id=\"rId1\" Type=\"{rel}/slideLayout\" Target=\"../slideLayouts/slideLayout1.xml\"/></Relationships>")),
            ("ppt/slides/_rels/slide2.xml.rels", format!("<Relationships><Relationship Id=\"rId1\" Type=\"{rel}/slideLayout\" Target=\"../slideLayouts/slideLayout1.xml\"/></Relationships>")),
            ("ppt/slideLayouts/slideLayout1.xml", format!("<p:sldLayout {ns}><p:cSld><p:spTree><p:sp><p:nvSpPr><p:cNvPr id=\"2\" name=\"T\"/><p:cNvSpPr/><p:nvPr><p:ph type=\"title\"/></p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x=\"457200\" y=\"274638\"/><a:ext cx=\"8229600\" cy=\"1143000\"/></a:xfrm></p:spPr></p:sp></p:spTree></p:cSld></p:sldLayout>")),
        ];
        let mut b = sex_archive::ArchiveBuilder::new(sex_archive::OutputFormat::Zip);
        for (n, x) in &files {
            b.add_file(
                n,
                x.len() as u64,
                0,
                sex_archive::VecReader::new(x.clone().into_bytes()),
            )
            .unwrap();
        }
        let mut zip = Vec::new();
        b.write(&mut zip, &mut sex_archive::no_progress).unwrap();
        let deck = import_pptx(&zip).unwrap();
        assert_eq!(deck.slide_count(), 2, "the master is not a slide");
        assert_eq!(deck.slides[0].title, "First", "sldIdLst order, by r:id");
        assert_eq!(deck.slides[1].title, "Second");
        let SlideElement::TextBox(tb) = &deck.slides[0].elements[0] else {
            panic!()
        };
        // 457200 EMU of 9144000 on a 1440 px wide 4:3 deck.
        assert!(
            (tb.bounds.x - 72.0).abs() < 0.5 && (tb.bounds.w - 1296.0).abs() < 0.5,
            "{:?}",
            tb.bounds
        );
        assert_eq!(deck.slide_emu, Some((9144000, 6858000)));
        // And it saves back at the same size with the title where it was.
        let again = import_pptx(&deck.export_pptx().unwrap()).unwrap();
        assert_eq!(again.slide_emu, Some((9144000, 6858000)));
        let SlideElement::TextBox(t2) = &again.slides[0].elements[0] else {
            panic!()
        };
        assert!((t2.bounds.x - tb.bounds.x).abs() < 0.5 && (t2.bounds.y - tb.bounds.y).abs() < 0.5);
    }
}
