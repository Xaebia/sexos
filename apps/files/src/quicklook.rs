// SPDX-License-Identifier: GPL-3.0-only
//! Loom Preview: instant side-pane file preview synthesis.
//!
//! Synthesizes rich, bounded previews for:
//! - Images (PNG, JPEG, WebP, GIF via `crates/sex-image` decode + BMP/PNM header inspect)
//! - PDF documents (version, page count, metadata & extracted text snippet + `vellum --thumb`)
//! - Office documents (DOCX, XLSX, PPTX, ODT, ODS, ODP via `crates/sex-office`)
//! - UTF-8 text & source code snippets with line numbers and Markdown heading outline
//! - Honest fallback labeling + bounded hex/ASCII header summary for unknown formats
//!
//! Pure `no_std` + `alloc` module; tested both in Cargo and via `rustc --edition 2021 --test`.

#[cfg(test)]
extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// Maximum bytes read from disk for lightweight text/header previews (16 KiB).
pub const MAX_PREVIEW_BYTES: usize = 16 * 1024;
/// Maximum bytes read from disk for container/document previews (Office ZIP, PDF, Images: 512 KiB).
pub const MAX_RICH_PREVIEW_BYTES: usize = 512 * 1024;
/// Maximum source/text lines included in a snippet preview.
pub const MAX_SNIPPET_LINES: usize = 24;
/// Maximum display characters per snippet line before ellipsis truncation.
pub const MAX_LINE_CHARS: usize = 96;
/// Maximum Markdown headings captured for the outline.
pub const MAX_OUTLINE_HEADINGS: usize = 16;
/// Maximum bytes formatted in a binary hex header dump (8 rows x 16 bytes).
pub const MAX_HEX_BYTES: usize = 128;
/// Side length of an inline QuickLook decoded image preview.
pub const QUICKLOOK_THUMB_SIDE: usize = 160;
#[cfg(not(test))]
const TILE_BG: u32 = 0x181C28;

/// Image metadata parsed from headers or `sex_image::decode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageMeta {
    pub format: &'static str,
    pub width: u32,
    pub height: u32,
    pub detail: &'static str,
}

/// High-level preview category synthesized for a file or folder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreviewKind {
    Directory,
    Empty,
    Image {
        meta: ImageMeta,
        thumb: Option<(usize, usize, Vec<u32>)>,
    },
    Pdf {
        version: String,
        pages: Option<usize>,
        title: String,
        author: String,
        snippet: Vec<String>,
        truncated: bool,
    },
    Office {
        format_label: &'static str,
        title: String,
        author: String,
        unit_label: &'static str,
        unit_count: usize,
        snippet: Vec<String>,
        truncated: bool,
    },
    Markdown {
        outline: Vec<(usize, String)>,
        snippet: Vec<String>,
        truncated: bool,
    },
    Text {
        language: &'static str,
        line_count: usize,
        snippet: Vec<String>,
        truncated: bool,
    },
    Binary {
        magic: &'static str,
        known_format: bool,
        hex_lines: Vec<String>,
        truncated: bool,
    },
}

/// Complete Preview payload ready for side-pane rendering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuickLookPreview {
    pub name: String,
    pub total_size: u64,
    pub inspected_bytes: usize,
    pub kind: PreviewKind,
}

/// UI state for the Loom Preview side-pane.
#[derive(Clone, Debug, Default)]
pub struct QuickLookState {
    pub open: bool,
    pub cached_path: Option<Vec<u8>>,
    pub preview: Option<QuickLookPreview>,
}

impl QuickLookState {
    pub const fn new() -> Self {
        Self {
            open: false,
            cached_path: None,
            preview: None,
        }
    }

    pub fn toggle(&mut self) -> bool {
        self.open = !self.open;
        if !self.open {
            self.cached_path = None;
            self.preview = None;
        }
        self.open
    }

    pub fn invalidate(&mut self) {
        self.cached_path = None;
        self.preview = None;
    }

    pub fn matches_path(&self, path: &[u8]) -> bool {
        self.cached_path.as_deref() == Some(path)
    }

    pub fn set(&mut self, path: Vec<u8>, preview: QuickLookPreview) {
        self.cached_path = Some(path);
        self.preview = Some(preview);
    }
}

/// Detects a display language name from a filename's extension or basename.
pub fn detect_language(name: &[u8]) -> &'static str {
    let base = name.rsplit(|b| *b == b'/').next().unwrap_or(name);
    if base.eq_ignore_ascii_case(b"makefile") || base.eq_ignore_ascii_case(b"gnumakefile") {
        return "Makefile";
    }
    if base.eq_ignore_ascii_case(b"dockerfile") {
        return "Dockerfile";
    }
    let Some(dot) = base.iter().rposition(|b| *b == b'.') else {
        return "Plain Text";
    };
    let ext = &base[dot + 1..];
    let mut lower = [0u8; 12];
    if ext.is_empty() || ext.len() > lower.len() {
        return "Plain Text";
    }
    for (dst, src) in lower.iter_mut().zip(ext) {
        *dst = src.to_ascii_lowercase();
    }
    match &lower[..ext.len()] {
        b"rs" => "Rust",
        b"c" | b"h" => "C",
        b"cc" | b"cpp" | b"cxx" | b"hpp" | b"hh" => "C++",
        b"py" | b"pyi" => "Python",
        b"js" | b"mjs" | b"cjs" => "JavaScript",
        b"ts" | b"tsx" => "TypeScript",
        b"jsx" => "JSX",
        b"md" | b"markdown" => "Markdown",
        b"toml" => "TOML",
        b"json" | b"jsonl" => "JSON",
        b"yaml" | b"yml" => "YAML",
        b"sh" | b"bash" | b"zsh" | b"qlue" => "Shell",
        b"html" | b"htm" => "HTML",
        b"css" | b"scss" => "CSS",
        b"xml" | b"svg" => "XML",
        b"sql" => "SQL",
        b"s" | b"asm" => "Assembly",
        b"go" => "Go",
        b"zig" => "Zig",
        b"lua" => "Lua",
        b"ini" | b"conf" | b"cfg" => "Config",
        b"csv" | b"tsv" => "CSV",
        b"log" => "Log",
        _ => "Plain Text",
    }
}

/// Inspects image dimensions directly from PNG, JPEG, GIF, WebP, BMP, or PPM/PGM/PBM headers.
pub fn inspect_image_header(bytes: &[u8]) -> Option<ImageMeta> {
    parse_png_header(bytes)
        .or_else(|| parse_jpeg_header(bytes))
        .or_else(|| parse_gif_header(bytes))
        .or_else(|| parse_webp_header(bytes))
        .or_else(|| parse_bmp_header(bytes))
        .or_else(|| parse_pnm_header(bytes))
}

fn parse_png_header(b: &[u8]) -> Option<ImageMeta> {
    if b.len() < 26 || &b[0..8] != b"\x89PNG\r\n\x1a\n" || &b[12..16] != b"IHDR" {
        return None;
    }
    let width = u32::from_be_bytes([b[16], b[17], b[18], b[19]]);
    let height = u32::from_be_bytes([b[20], b[21], b[22], b[23]]);
    let detail = match b[25] {
        0 => "Grayscale",
        2 => "RGB",
        3 => "Indexed",
        4 => "Grayscale+Alpha",
        6 => "RGBA",
        _ => "PNG",
    };
    Some(ImageMeta {
        format: "PNG",
        width,
        height,
        detail,
    })
}

fn parse_jpeg_header(b: &[u8]) -> Option<ImageMeta> {
    if b.len() < 4 || b[0] != 0xFF || b[1] != 0xD8 {
        return None;
    }
    let mut i = 2usize;
    while i + 3 < b.len() {
        while i < b.len() && b[i] != 0xFF {
            i += 1;
        }
        while i < b.len() && b[i] == 0xFF {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        let marker = b[i];
        i += 1;
        if matches!(marker, 0x01 | 0xD0..=0xD9) {
            if marker == 0xD9 {
                break;
            }
            continue;
        }
        if i + 2 > b.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([b[i], b[i + 1]]) as usize;
        if seg_len < 2 || i + seg_len > b.len() {
            break;
        }
        let is_sof = matches!(
            marker,
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
        );
        if is_sof && seg_len >= 7 {
            let height = u16::from_be_bytes([b[i + 3], b[i + 4]]) as u32;
            let width = u16::from_be_bytes([b[i + 5], b[i + 6]]) as u32;
            let detail = if marker == 0xC2 {
                "Progressive"
            } else {
                "Baseline"
            };
            return Some(ImageMeta {
                format: "JPEG",
                width,
                height,
                detail,
            });
        }
        i += seg_len;
    }
    None
}

fn parse_gif_header(b: &[u8]) -> Option<ImageMeta> {
    if b.len() < 10 || (!b.starts_with(b"GIF87a") && !b.starts_with(b"GIF89a")) {
        return None;
    }
    let width = u16::from_le_bytes([b[6], b[7]]) as u32;
    let height = u16::from_le_bytes([b[8], b[9]]) as u32;
    let detail = if b.starts_with(b"GIF89a") { "GIF89a" } else { "GIF87a" };
    Some(ImageMeta {
        format: "GIF",
        width,
        height,
        detail,
    })
}

fn parse_webp_header(b: &[u8]) -> Option<ImageMeta> {
    if b.len() < 25 || &b[0..4] != b"RIFF" || &b[8..12] != b"WEBP" {
        return None;
    }
    let chunk = &b[12..16];
    if chunk == b"VP8X" && b.len() >= 30 {
        let w = 1 + (b[24] as u32 | ((b[25] as u32) << 8) | ((b[26] as u32) << 16));
        let h = 1 + (b[27] as u32 | ((b[28] as u32) << 8) | ((b[29] as u32) << 16));
        return Some(ImageMeta {
            format: "WebP",
            width: w,
            height: h,
            detail: "Extended",
        });
    }
    if chunk == b"VP8 " && b.len() >= 30 && b[23] == 0x9D && b[24] == 0x01 && b[25] == 0x2A {
        let w = (u16::from_le_bytes([b[26], b[27]]) & 0x3FFF) as u32;
        let h = (u16::from_le_bytes([b[28], b[29]]) & 0x3FFF) as u32;
        return Some(ImageMeta {
            format: "WebP",
            width: w,
            height: h,
            detail: "Lossy",
        });
    }
    if chunk == b"VP8L" && b.len() >= 25 && b[20] == 0x2F {
        let bits = u32::from_le_bytes([b[21], b[22], b[23], b[24]]);
        let w = (bits & 0x3FFF) + 1;
        let h = ((bits >> 14) & 0x3FFF) + 1;
        return Some(ImageMeta {
            format: "WebP",
            width: w,
            height: h,
            detail: "Lossless",
        });
    }
    None
}

fn parse_bmp_header(b: &[u8]) -> Option<ImageMeta> {
    if b.len() < 30 || &b[0..2] != b"BM" {
        return None;
    }
    let dib_size = u32::from_le_bytes([b[14], b[15], b[16], b[17]]);
    if dib_size < 12 {
        return None;
    }
    let (width, height, bpp) = if dib_size == 12 {
        let w = u16::from_le_bytes([b[18], b[19]]) as u32;
        let h = u16::from_le_bytes([b[20], b[21]]) as u32;
        let bits = u16::from_le_bytes([b[24], b[25]]);
        (w, h, bits)
    } else {
        let w = i32::from_le_bytes([b[18], b[19], b[20], b[21]]).unsigned_abs();
        let h = i32::from_le_bytes([b[22], b[23], b[24], b[25]]).unsigned_abs();
        let bits = u16::from_le_bytes([b[28], b[29]]);
        (w, h, bits)
    };
    let detail = match bpp {
        32 => "32-bit BGRA",
        24 => "24-bit BGR",
        16 => "16-bit",
        8 => "8-bit Indexed",
        1 => "1-bit Mono",
        _ => "Bitmap",
    };
    Some(ImageMeta {
        format: "BMP",
        width,
        height,
        detail,
    })
}

fn parse_pnm_header(b: &[u8]) -> Option<ImageMeta> {
    if b.len() < 7 || b[0] != b'P' || !(b'1'..=b'6').contains(&b[1]) {
        return None;
    }
    if !b[2].is_ascii_whitespace() && b[2] != b'#' {
        return None;
    }
    let (format, detail) = match b[1] {
        b'1' => ("PBM", "ASCII Bitmap"),
        b'2' => ("PGM", "ASCII Graymap"),
        b'3' => ("PPM", "ASCII Pixmap"),
        b'4' => ("PBM", "Raw Bitmap"),
        b'5' => ("PGM", "Raw Graymap"),
        b'6' => ("PPM", "Raw Pixmap"),
        _ => return None,
    };
    let mut i = 2usize;
    let mut nums = [0u32; 2];
    let mut got = 0usize;
    while i < b.len() && got < 2 {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < b.len() && b[i] == b'#' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return None;
        }
        let val = core::str::from_utf8(&b[start..i]).ok()?.parse::<u32>().ok()?;
        nums[got] = val;
        got += 1;
    }
    if got < 2 || nums[0] == 0 || nums[1] == 0 {
        return None;
    }
    Some(ImageMeta {
        format,
        width: nums[0],
        height: nums[1],
        detail,
    })
}

/// Detects common binary container or executable magic signatures.
/// Returns `(description, known_format)`.
pub fn detect_magic_honest(b: &[u8]) -> (&'static str, bool) {
    if b.starts_with(b"\x7FELF") {
        return ("ELF Executable / Object", true);
    }
    if b.starts_with(b"\xCF\xFA\xED\xFE") || b.starts_with(b"\xFE\xED\xFA\xCF") {
        return ("Mach-O 64-bit Binary", true);
    }
    if b.starts_with(b"MZ") {
        return ("PE/COFF Executable", true);
    }
    if b.starts_with(b"%PDF-") {
        return ("PDF Document", true);
    }
    if b.starts_with(b"PK\x03\x04") || b.starts_with(b"PK\x05\x06") {
        return ("ZIP Archive", true);
    }
    if b.starts_with(b"\x1F\x8B") {
        return ("GZIP Compressed Data", true);
    }
    if b.starts_with(b"\x28\xB5\x2F\xFD") {
        return ("Zstandard Archive", true);
    }
    if b.starts_with(b"\xFD7zXZ\x00") {
        return ("XZ Compressed Data", true);
    }
    if b.starts_with(b"\x00asm") {
        return ("WebAssembly Module", true);
    }
    if b.starts_with(b"SQLite format 3\0") {
        return ("SQLite 3 Database", true);
    }
    if b.starts_with(b"GIF87a") || b.starts_with(b"GIF89a") {
        return ("GIF Image", true);
    }
    if b.len() >= 12 && &b[0..4] == b"RIFF" && &b[8..12] == b"WEBP" {
        return ("WebP Image", true);
    }
    if b.starts_with(b"fLaC") {
        return ("FLAC Audio", true);
    }
    if b.starts_with(b"OggS") {
        return ("Ogg Container", true);
    }
    if b.starts_with(b"ID3") {
        return ("MP3 Audio (ID3)", true);
    }
    ("Unknown / Unsupported Binary Format", false)
}

#[cfg(test)]
#[allow(dead_code)]
pub fn detect_magic(b: &[u8]) -> &'static str {
    let (label, known) = detect_magic_honest(b);
    if known { label } else { "Binary Data" }
}

/// Extracts ATX headings (`#` .. `######`) from Markdown text, skipping fenced code blocks.
pub fn extract_markdown_outline(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut in_fence = false;
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let level = trimmed.bytes().take_while(|b| *b == b'#').count();
        if (1..=6).contains(&level) && trimmed.as_bytes().get(level) == Some(&b' ') {
            let title = trimmed[level + 1..].trim().trim_end_matches('#').trim();
            if !title.is_empty() {
                out.push((level, truncate_chars(title, MAX_LINE_CHARS)));
                if out.len() >= MAX_OUTLINE_HEADINGS {
                    break;
                }
            }
        }
    }
    out
}

/// Formats up to `max_bytes` of binary data into canonical `OFFSET  HEX  |ASCII|` rows.
pub fn format_hex_dump(bytes: &[u8], max_bytes: usize) -> Vec<String> {
    let cap = bytes.len().min(max_bytes);
    let mut lines = Vec::new();
    let mut offset = 0usize;
    while offset < cap {
        let chunk = &bytes[offset..(offset + 16).min(cap)];
        let mut row = format!("{:04x}  ", offset);
        for i in 0..16 {
            if i < chunk.len() {
                row.push_str(&format!("{:02x} ", chunk[i]));
            } else {
                row.push_str("   ");
            }
            if i == 7 {
                row.push(' ');
            }
        }
        row.push_str(" |");
        for &b in chunk {
            let ch = if (0x20..=0x7E).contains(&b) {
                b as char
            } else {
                '.'
            };
            row.push(ch);
        }
        row.push('|');
        lines.push(row);
        offset += 16;
    }
    lines
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    let mut count = 0usize;
    for ch in s.chars() {
        if count >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
        count += 1;
    }
    out
}

fn format_numbered_snippet(text: &str) -> (Vec<String>, usize, bool) {
    let mut lines = Vec::new();
    let mut total_lines = 0usize;
    let mut truncated = false;
    for line in text.lines() {
        total_lines += 1;
        if lines.len() < MAX_SNIPPET_LINES {
            let clean = line.trim_end_matches('\r');
            lines.push(format!(
                "{:>3} | {}",
                total_lines,
                truncate_chars(clean, MAX_LINE_CHARS)
            ));
        } else {
            truncated = true;
        }
    }
    (lines, total_lines, truncated)
}

fn utf8_prefix(bytes: &[u8]) -> Option<&str> {
    if bytes.iter().take(4096).any(|&b| b == 0) {
        return None;
    }
    match core::str::from_utf8(bytes) {
        Ok(s) => Some(s),
        Err(e) => {
            let valid = e.valid_up_to();
            if valid > 0 && bytes.len().saturating_sub(valid) < 4 {
                core::str::from_utf8(&bytes[..valid]).ok()
            } else {
                None
            }
        }
    }
}

/// Extracts metadata & searchable text from raw PDF bytes (`%PDF-`) in pure `no_std`.
/// Supports uncompressed content streams and zlib/FlateDecode streams (`miniz_oxide`).
pub fn extract_pdf_text(bytes: &[u8]) -> Option<(String, Option<usize>, String, String, String)> {
    if !bytes.starts_with(b"%PDF-") {
        return None;
    }
    let ver_line = bytes[5..]
        .split(|&b| b == b'\n' || b == b'\r')
        .next()
        .and_then(|s| core::str::from_utf8(s).ok())
        .unwrap_or("1.x");
    let version = String::from(ver_line.trim());
    let pages = find_pdf_page_count(bytes);
    let title = find_pdf_info_field(bytes, b"/Title").unwrap_or_default();
    let author = find_pdf_info_field(bytes, b"/Author").unwrap_or_default();

    let mut text = String::new();
    // Scan `stream` .. `endstream` blocks for text operators (`Tj`, `TJ`, `'`, `"`).
    let mut pos = 0usize;
    while let Some(s_off) = find_subslice(&bytes[pos..], b"stream") {
        let hdr_start = pos + s_off;
        let dict_window_start = hdr_start.saturating_sub(256);
        let dict_slice = &bytes[dict_window_start..hdr_start];
        let mut body_start = hdr_start + 6;
        if bytes.get(body_start) == Some(&b'\r') {
            body_start += 1;
        }
        if bytes.get(body_start) == Some(&b'\n') {
            body_start += 1;
        } else {
            pos = hdr_start + 6;
            continue;
        }
        let Some(end_off) = find_subslice(&bytes[body_start..], b"endstream") else {
            break;
        };
        let mut body_end = body_start + end_off;
        while body_end > body_start && (bytes[body_end - 1] == b'\n' || bytes[body_end - 1] == b'\r') {
            body_end -= 1;
        }
        let raw_stream = &bytes[body_start..body_end];
        let flate = find_subslice(dict_slice, b"/FlateDecode").is_some();
        if flate {
            if let Some(decompressed) = inflate_zlib_bounded(raw_stream, 256 * 1024) {
                extract_pdf_text_ops(&decompressed, &mut text);
            }
        } else {
            extract_pdf_text_ops(raw_stream, &mut text);
        }
        pos = body_start + end_off + 9;
        if text.len() >= 16 * 1024 {
            break;
        }
    }

    Some((version, pages, title, author, text))
}

#[cfg(not(test))]
fn inflate_zlib_bounded(raw: &[u8], limit: usize) -> Option<Vec<u8>> {
    miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(raw, limit).ok()
}

#[cfg(test)]
fn inflate_zlib_bounded(_raw: &[u8], _limit: usize) -> Option<Vec<u8>> {
    // Standalone `rustc --test` builds without external crates; uncompressed PDF streams
    // are still parsed directly in unit tests while Cargo builds use `miniz_oxide`.
    None
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn find_pdf_page_count(bytes: &[u8]) -> Option<usize> {
    let mut best: Option<usize> = None;
    let mut pos = 0usize;
    while let Some(off) = find_subslice(&bytes[pos..], b"/Count") {
        let start = pos + off + 6;
        let mut i = start;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let d_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i > d_start {
            if let Ok(n) = core::str::from_utf8(&bytes[d_start..i]).unwrap_or("").parse::<usize>() {
                if n > 0 && best.map_or(true, |b| n > b) {
                    best = Some(n);
                }
            }
        }
        pos = start;
    }
    best
}

fn find_pdf_info_field(bytes: &[u8], key: &[u8]) -> Option<String> {
    let mut pos = 0usize;
    while let Some(off) = find_subslice(&bytes[pos..], key) {
        let mut i = pos + off + key.len();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if bytes.get(i) == Some(&b'(') {
            if let Some((s, _)) = read_pdf_literal(&bytes[i..]) {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    return Some(String::from(trimmed));
                }
            }
        }
        pos = i;
    }
    None
}

fn read_pdf_literal(bytes: &[u8]) -> Option<(String, usize)> {
    if bytes.first() != Some(&b'(') {
        return None;
    }
    let mut out = String::new();
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b'(' => {
                if depth > 0 {
                    out.push('(');
                }
                depth += 1;
                i += 1;
            }
            b')' => {
                depth = depth.saturating_sub(1);
                i += 1;
                if depth == 0 {
                    return Some((out, i));
                }
                out.push(')');
            }
            b'\\' => {
                i += 1;
                if i >= bytes.len() {
                    break;
                }
                match bytes[i] {
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'(' | b')' | b'\\' => out.push(bytes[i] as char),
                    _ => out.push(bytes[i] as char),
                }
                i += 1;
            }
            c if (0x20..=0x7E).contains(&c) => {
                out.push(c as char);
                i += 1;
            }
            _ => {
                out.push(' ');
                i += 1;
            }
        }
    }
    None
}

fn extract_pdf_text_ops(stream: &[u8], out: &mut String) {
    let mut i = 0usize;
    let mut line_buf = String::new();
    while i < stream.len() {
        if stream[i] == b'(' {
            if let Some((s, consumed)) = read_pdf_literal(&stream[i..]) {
                let next_tail = &stream[i + consumed..];
                let trimmed = next_tail.iter().position(|b| !b.is_ascii_whitespace()).map_or(&b""[..], |k| &next_tail[k..]);
                if trimmed.starts_with(b"Tj") || trimmed.starts_with(b"'") || trimmed.starts_with(b"\"") || trimmed.starts_with(b"]") || next_tail.contains(&b'(') {
                    if !s.is_empty() {
                        if !line_buf.is_empty() && !line_buf.ends_with(' ') {
                            line_buf.push(' ');
                        }
                        line_buf.push_str(&s);
                    }
                }
                i += consumed;
                continue;
            }
        } else if (stream[i] == b'T' && matches!(stream.get(i + 1), Some(b'd' | b'D' | b'*')))
            || (stream[i] == b'E' && stream.get(i + 1) == Some(&b'T'))
        {
            let clean = line_buf.trim();
            if !clean.is_empty() {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(clean);
                line_buf.clear();
                if out.len() >= 16 * 1024 {
                    break;
                }
            }
        }
        i += 1;
    }
    let clean = line_buf.trim();
    if !clean.is_empty() && out.len() < 16 * 1024 {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(clean);
    }
}

#[cfg(not(test))]
fn decode_image_preview(bytes: &[u8]) -> Option<(ImageMeta, (usize, usize, Vec<u32>))> {
    let img = sex_image::decode(bytes, &sex_image::Limits::PHOTO).ok()?;
    let fmt = inspect_image_header(bytes).map_or("Image", |m| m.format);
    let detail = inspect_image_header(bytes).map_or("Decoded RGBA", |m| m.detail);
    let meta = ImageMeta {
        format: fmt,
        width: img.width as u32,
        height: img.height as u32,
        detail,
    };
    let small = img.fit_within(QUICKLOOK_THUMB_SIDE, QUICKLOOK_THUMB_SIDE).ok()?;
    let px = small
        .pixels
        .iter()
        .map(|p| {
            let a = p >> 24;
            let mix = |s: u32| ((((TILE_BG >> s) & 0xFF) * (255 - a) + ((p >> s) & 0xFF) * a) / 255) << s;
            mix(16) | mix(8) | mix(0)
        })
        .collect();
    Some((meta, (small.width, small.height, px)))
}

#[cfg(test)]
fn decode_image_preview(_bytes: &[u8]) -> Option<(ImageMeta, (usize, usize, Vec<u32>))> {
    None
}

#[cfg(not(test))]
fn extract_office_preview(name: &[u8], bytes: &[u8]) -> Option<PreviewKind> {
    let p = sex_office::preview::extract_preview(name, bytes)?;
    Some(PreviewKind::Office {
        format_label: p.format.label(),
        title: p.title,
        author: p.author,
        unit_label: p.unit_label,
        unit_count: p.unit_count,
        snippet: p.snippet,
        truncated: p.truncated,
    })
}

#[cfg(test)]
fn extract_office_preview(_name: &[u8], _bytes: &[u8]) -> Option<PreviewKind> {
    None
}

/// Synthesizes a rich QuickLook preview from `head_bytes`.
pub fn synthesize(name: &[u8], total_size: u64, head_bytes: &[u8], is_dir: bool) -> QuickLookPreview {
    let display_name = core::str::from_utf8(name).unwrap_or("?");
    let capped = &head_bytes[..head_bytes.len().min(MAX_RICH_PREVIEW_BYTES)];
    let size_capped = total_size > capped.len() as u64;

    if is_dir {
        return QuickLookPreview {
            name: String::from(display_name),
            total_size,
            inspected_bytes: 0,
            kind: PreviewKind::Directory,
        };
    }

    if total_size == 0 && capped.is_empty() {
        return QuickLookPreview {
            name: String::from(display_name),
            total_size: 0,
            inspected_bytes: 0,
            kind: PreviewKind::Empty,
        };
    }

    if let Some((meta, thumb)) = decode_image_preview(capped) {
        return QuickLookPreview {
            name: String::from(display_name),
            total_size,
            inspected_bytes: capped.len(),
            kind: PreviewKind::Image {
                meta,
                thumb: Some(thumb),
            },
        };
    }

    if let Some(meta) = inspect_image_header(capped) {
        return QuickLookPreview {
            name: String::from(display_name),
            total_size,
            inspected_bytes: capped.len(),
            kind: PreviewKind::Image { meta, thumb: None },
        };
    }

    if let Some((version, pages, title, author, pdf_text)) = extract_pdf_text(capped) {
        let mut snippet = Vec::new();
        for line in pdf_text.lines() {
            let clean = line.trim();
            if !clean.is_empty() {
                snippet.push(truncate_chars(clean, MAX_LINE_CHARS));
                if snippet.len() >= 12 {
                    break;
                }
            }
        }
        return QuickLookPreview {
            name: String::from(display_name),
            total_size,
            inspected_bytes: capped.len(),
            kind: PreviewKind::Pdf {
                version,
                pages,
                title,
                author,
                snippet,
                truncated: size_capped,
            },
        };
    }

    if let Some(office) = extract_office_preview(name, capped) {
        return QuickLookPreview {
            name: String::from(display_name),
            total_size,
            inspected_bytes: capped.len(),
            kind: office,
        };
    }

    let text_capped = &capped[..capped.len().min(MAX_PREVIEW_BYTES)];
    let text_size_capped = total_size > text_capped.len() as u64;
    if let Some(text) = utf8_prefix(text_capped) {
        let language = detect_language(name);
        let (snippet, line_count, line_truncated) = format_numbered_snippet(text);
        let truncated = text_size_capped || line_truncated;
        if language == "Markdown" {
            let outline = extract_markdown_outline(text);
            return QuickLookPreview {
                name: String::from(display_name),
                total_size,
                inspected_bytes: text_capped.len(),
                kind: PreviewKind::Markdown {
                    outline,
                    snippet,
                    truncated,
                },
            };
        }
        return QuickLookPreview {
            name: String::from(display_name),
            total_size,
            inspected_bytes: text_capped.len(),
            kind: PreviewKind::Text {
                language,
                line_count,
                snippet,
                truncated,
            },
        };
    }

    let (magic, known_format) = detect_magic_honest(capped);
    let hex_lines = format_hex_dump(capped, MAX_HEX_BYTES);
    let truncated = size_capped || capped.len() > MAX_HEX_BYTES;
    QuickLookPreview {
        name: String::from(display_name),
        total_size,
        inspected_bytes: capped.len(),
        kind: PreviewKind::Binary {
            magic,
            known_format,
            hex_lines,
            truncated,
        },
    }
}

impl QuickLookPreview {
    /// Returns decoded inline thumbnail pixels if this preview produced one.
    pub fn thumb_pixels(&self) -> Option<(usize, usize, &[u32])> {
        match &self.kind {
            PreviewKind::Image { thumb: Some((w, h, px)), .. } => Some((*w, *h, px.as_slice())),
            _ => None,
        }
    }

    /// Compact summary string for the Loom side-pane preview panel.
    pub fn summary_note(&self) -> String {
        match &self.kind {
            PreviewKind::Directory => String::from("Folder (Enter opens)"),
            PreviewKind::Empty => String::from("Empty file (0 bytes)"),
            PreviewKind::Image { meta, .. } => {
                format!("{} {}x{} ({})", meta.format, meta.width, meta.height, meta.detail)
            }
            PreviewKind::Pdf { version, pages, title, snippet, .. } => {
                let pg = pages.map_or(String::from("?"), |p| format!("{}", p));
                let mut s = format!("PDF {} • {} pages", version, pg);
                if !title.is_empty() {
                    s.push_str(&format!("\nTitle: {}", truncate_chars(title, 48)));
                }
                for line in snippet.iter().take(4) {
                    s.push('\n');
                    s.push_str(&truncate_chars(line, 44));
                }
                s
            }
            PreviewKind::Office { format_label, title, unit_label, unit_count, snippet, .. } => {
                let mut s = format!("{} • {} {}", format_label, unit_count, unit_label);
                if !title.is_empty() {
                    s.push_str(&format!("\nTitle: {}", truncate_chars(title, 48)));
                }
                for line in snippet.iter().take(4) {
                    s.push('\n');
                    s.push_str(&truncate_chars(line, 44));
                }
                s
            }
            PreviewKind::Markdown { outline, snippet, .. } => {
                let mut s = format!("Markdown ({} headings)", outline.len());
                for line in snippet.iter().take(4) {
                    s.push('\n');
                    s.push_str(&truncate_chars(line, 44));
                }
                s
            }
            PreviewKind::Text { language, line_count, snippet, .. } => {
                let mut s = format!("{} ({} lines)", language, line_count);
                for line in snippet.iter().take(4) {
                    s.push('\n');
                    s.push_str(&truncate_chars(line, 44));
                }
                s
            }
            PreviewKind::Binary { magic, known_format, .. } => {
                if *known_format {
                    format!("{} (no inline preview)", magic)
                } else {
                    String::from("Unknown format (no preview)")
                }
            }
        }
    }

    /// Renders a clean text representation of the Preview side-pane.
    pub fn render_pane(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "--- Preview: {} ({} bytes) ---\n",
            self.name, self.total_size
        ));
        match &self.kind {
            PreviewKind::Directory => {
                out.push_str("  [Folder] Press Enter to open.\n");
            }
            PreviewKind::Empty => {
                out.push_str("  (empty file)\n");
            }
            PreviewKind::Image { meta, .. } => {
                out.push_str(&format!(
                    "  Image: {}  {}x{} px  ({})\n",
                    meta.format, meta.width, meta.height, meta.detail
                ));
            }
            PreviewKind::Pdf { version, pages, title, author, snippet, truncated } => {
                let pg = pages.map_or(String::from("unknown"), |p| format!("{}", p));
                out.push_str(&format!("  PDF {}  ({} pages)\n", version, pg));
                if !title.is_empty() {
                    out.push_str(&format!("  Title: {}\n", title));
                }
                if !author.is_empty() {
                    out.push_str(&format!("  Author: {}\n", author));
                }
                for line in snippet {
                    out.push_str("  ");
                    out.push_str(line);
                    out.push('\n');
                }
                if *truncated {
                    out.push_str("  ... (preview capped)\n");
                }
            }
            PreviewKind::Office { format_label, title, author, unit_label, unit_count, snippet, truncated } => {
                out.push_str(&format!("  {}  ({} {})\n", format_label, unit_count, unit_label));
                if !title.is_empty() {
                    out.push_str(&format!("  Title: {}\n", title));
                }
                if !author.is_empty() {
                    out.push_str(&format!("  Author: {}\n", author));
                }
                for line in snippet {
                    out.push_str("  ");
                    out.push_str(line);
                    out.push('\n');
                }
                if *truncated {
                    out.push_str("  ... (preview capped)\n");
                }
            }
            PreviewKind::Markdown { outline, snippet, truncated } => {
                if !outline.is_empty() {
                    out.push_str("  Outline:\n");
                    for (level, title) in outline {
                        for _ in 0..*level {
                            out.push_str("  ");
                        }
                        out.push_str(&format!("- {}\n", title));
                    }
                    out.push('\n');
                }
                for line in snippet {
                    out.push_str("  ");
                    out.push_str(line);
                    out.push('\n');
                }
                if *truncated {
                    out.push_str("  ... (preview capped)\n");
                }
            }
            PreviewKind::Text { language, line_count, snippet, truncated } => {
                out.push_str(&format!(
                    "  Language: {}  ({} lines inspected)\n",
                    language, line_count
                ));
                for line in snippet {
                    out.push_str("  ");
                    out.push_str(line);
                    out.push('\n');
                }
                if *truncated {
                    out.push_str("  ... (preview capped)\n");
                }
            }
            PreviewKind::Binary { magic, known_format, hex_lines, truncated } => {
                if *known_format {
                    out.push_str(&format!("  Type: {} (preview not supported)\n", magic));
                } else {
                    out.push_str("  Type: Unknown / Unsupported Format (no preview provider)\n");
                }
                for line in hex_lines {
                    out.push_str("  ");
                    out.push_str(line);
                    out.push('\n');
                }
                if *truncated {
                    out.push_str("  ... (binary header capped)\n");
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_languages() {
        assert_eq!(detect_language(b"loom.rs"), "Rust");
        assert_eq!(detect_language(b"README.md"), "Markdown");
        assert_eq!(detect_language(b"Cargo.toml"), "TOML");
        assert_eq!(detect_language(b"Makefile"), "Makefile");
        assert_eq!(detect_language(b"script.qlue"), "Shell");
        assert_eq!(detect_language(b"unknown"), "Plain Text");
    }

    #[test]
    fn inspects_png_jpeg_gif_webp_bmp_and_ppm_headers() {
        let mut png = [0u8; 32];
        png[0..8].copy_from_slice(b"\x89PNG\r\n\x1a\n");
        png[12..16].copy_from_slice(b"IHDR");
        png[16..20].copy_from_slice(&640u32.to_be_bytes());
        png[20..24].copy_from_slice(&480u32.to_be_bytes());
        png[24] = 8;
        png[25] = 6;
        let meta = inspect_image_header(&png).expect("png header");
        assert_eq!(meta, ImageMeta { format: "PNG", width: 640, height: 480, detail: "RGBA" });

        let jpeg: &[u8] = &[
            0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00,
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x04, 0x38, 0x07, 0x80, 0x03, 0x01, 0x11, 0x00,
        ];
        let meta = inspect_image_header(jpeg).expect("jpeg header");
        assert_eq!((meta.format, meta.width, meta.height, meta.detail), ("JPEG", 1920, 1080, "Baseline"));

        let mut gif = [0u8; 10];
        gif[0..6].copy_from_slice(b"GIF89a");
        gif[6..8].copy_from_slice(&320u16.to_le_bytes());
        gif[8..10].copy_from_slice(&200u16.to_le_bytes());
        let meta = inspect_image_header(&gif).expect("gif header");
        assert_eq!((meta.format, meta.width, meta.height), ("GIF", 320, 200));

        let mut webp = [0u8; 25];
        webp[0..4].copy_from_slice(b"RIFF");
        webp[8..16].copy_from_slice(b"WEBPVP8L");
        webp[20] = 0x2F;
        let bits: u32 = 511 | (255 << 14);
        webp[21..25].copy_from_slice(&bits.to_le_bytes());
        let meta = inspect_image_header(&webp).expect("webp header");
        assert_eq!((meta.format, meta.width, meta.height, meta.detail), ("WebP", 512, 256, "Lossless"));

        let mut bmp = [0u8; 34];
        bmp[0..2].copy_from_slice(b"BM");
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&320i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&(-240i32).to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        let meta = inspect_image_header(&bmp).expect("bmp header");
        assert_eq!((meta.format, meta.width, meta.height), ("BMP", 320, 240));

        let ppm = b"P6\n# generated by loom\n800 600\n255\n\x00\x01\x02";
        let meta = inspect_image_header(ppm).expect("ppm header");
        assert_eq!((meta.format, meta.width, meta.height), ("PPM", 800, 600));
    }

    #[test]
    fn synthesizes_pdf_metadata_pages_and_text() {
        let pdf = b"%PDF-1.7\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n\
            2 0 obj<</Type/Pages/Count 3>>endobj\n\
            3 0 obj<</Title(Annual Report)/Author(SexOS)>>endobj\n\
            4 0 obj<</Length 32>>stream\nBT (Hello Vellum PDF) Tj ET\nendstream\nendobj\n";
        let p = synthesize(b"report.pdf", pdf.len() as u64, pdf, false);
        match &p.kind {
            PreviewKind::Pdf { version, pages, title, author, snippet, .. } => {
                assert_eq!(version, "1.7");
                assert_eq!(*pages, Some(3));
                assert_eq!(title, "Annual Report");
                assert_eq!(author, "SexOS");
                assert!(snippet.iter().any(|l| l.contains("Hello Vellum PDF")));
            }
            other => panic!("expected Pdf preview, got {:?}", other),
        }
    }

    #[test]
    fn synthesizes_markdown_outline_and_skips_code_fences() {
        let md = b"# Loom Guide\n\nIntro\n\n```sh\n# not a heading\n```\n\n## Preview\n### Images\n";
        let p = synthesize(b"guide.md", md.len() as u64, md, false);
        match &p.kind {
            PreviewKind::Markdown { outline, snippet, truncated } => {
                assert_eq!(
                    outline,
                    &alloc::vec![
                        (1, String::from("Loom Guide")),
                        (2, String::from("Preview")),
                        (3, String::from("Images")),
                    ]
                );
                assert!(!truncated);
                assert!(snippet[0].contains("1 | # Loom Guide"));
            }
            other => panic!("expected Markdown preview, got {:?}", other),
        }
        let rendered = p.render_pane();
        assert!(rendered.contains("Outline:"));
        assert!(rendered.contains("- Preview"));
    }

    #[test]
    fn synthesizes_text_with_line_numbers_and_strict_size_cap() {
        let mut huge = Vec::new();
        for i in 1..=60 {
            huge.extend_from_slice(format!("let line_{} = {};\n", i, i).as_bytes());
        }
        let fake_total_size = 500 * 1024 * 1024;
        let p = synthesize(b"main.rs", fake_total_size, &huge, false);
        match &p.kind {
            PreviewKind::Text { language, snippet, truncated, .. } => {
                assert_eq!(*language, "Rust");
                assert_eq!(snippet.len(), MAX_SNIPPET_LINES);
                assert!(snippet[0].contains("1 | let line_1 = 1;"));
                assert!(*truncated);
            }
            other => panic!("expected Text preview, got {:?}", other),
        }
    }

    #[test]
    fn synthesizes_binary_magic_and_honest_unknown_label() {
        let mut elf = alloc::vec![0u8; 512];
        elf[0..4].copy_from_slice(b"\x7FELF");
        elf[4] = 2;
        let p = synthesize(b"spindle", 2_000_000, &elf, false);
        match &p.kind {
            PreviewKind::Binary { magic, known_format, hex_lines, truncated } => {
                assert_eq!(*magic, "ELF Executable / Object");
                assert!(*known_format);
                assert_eq!(hex_lines.len(), MAX_HEX_BYTES / 16);
                assert!(hex_lines[0].starts_with("0000  7f 45 4c 46"));
                assert!(*truncated);
            }
            other => panic!("expected Binary preview, got {:?}", other),
        }

        let mystery = [0x00u8, 0xFA, 0xCE, 0xB0, 0x0C, 0x99, 0x11, 0x22];
        let unknown = synthesize(b"blob.xyz", 8, &mystery, false);
        assert!(unknown.summary_note().contains("Unknown format"));
        assert!(unknown.render_pane().contains("Unknown / Unsupported Format"));
    }

    #[test]
    fn quicklook_state_toggle_and_cache() {
        let mut st = QuickLookState::new();
        assert!(!st.open);
        assert!(st.toggle());
        let p = synthesize(b"empty.txt", 0, b"", false);
        assert_eq!(p.kind, PreviewKind::Empty);
        st.set(b"/empty.txt".to_vec(), p);
        assert!(st.matches_path(b"/empty.txt"));
        assert!(!st.toggle());
        assert!(!st.matches_path(b"/empty.txt"));
    }
}
