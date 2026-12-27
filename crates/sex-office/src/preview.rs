// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]` Office document preview and text extraction (`DOCX`, `XLSX`, `PPTX`,
//! `ODT`, `ODS`, `ODP`) built over `sex_archive`.
//!
//! Bounded memory and bounded output: never allocates unbounded buffers on zip bombs or
//! corrupted XML containers, and cleanly labels unknown or malformed containers.

#[cfg(test)]
extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use sex_archive::{no_progress, Archive, Format, IoError, Sink};

/// Maximum uncompressed bytes extracted from a single XML member (1 MiB).
pub const MAX_MEMBER_BYTES: usize = 1024 * 1024;
/// Maximum extracted text characters retained for search/indexing.
pub const MAX_EXTRACT_CHARS: usize = 32 * 1024;
/// Maximum lines returned in a QuickLook snippet.
pub const MAX_SNIPPET_LINES: usize = 18;
/// Maximum characters per snippet line.
pub const MAX_LINE_CHARS: usize = 96;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OfficeFormat {
    Docx,
    Xlsx,
    Pptx,
    Odt,
    Ods,
    Odp,
}

impl OfficeFormat {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Docx => "Word Document (DOCX)",
            Self::Xlsx => "Excel Workbook (XLSX)",
            Self::Pptx => "PowerPoint Deck (PPTX)",
            Self::Odt => "OpenDocument Text (ODT)",
            Self::Ods => "OpenDocument Spreadsheet (ODS)",
            Self::Odp => "OpenDocument Presentation (ODP)",
        }
    }

    pub const fn short_code(self) -> &'static str {
        match self {
            Self::Docx => "DOCX",
            Self::Xlsx => "XLSX",
            Self::Pptx => "PPTX",
            Self::Odt => "ODT",
            Self::Ods => "ODS",
            Self::Odp => "ODP",
        }
    }

    pub const fn unit_label(self) -> &'static str {
        match self {
            Self::Docx | Self::Odt => "paragraphs",
            Self::Xlsx | Self::Ods => "sheets",
            Self::Pptx | Self::Odp => "slides",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OfficePreview {
    pub format: OfficeFormat,
    pub title: String,
    pub author: String,
    pub unit_label: &'static str,
    pub unit_count: usize,
    pub snippet: Vec<String>,
    pub full_text: String,
    pub truncated: bool,
}

struct BoundedVecSink {
    out: Vec<u8>,
    limit: usize,
}

impl BoundedVecSink {
    fn new(limit: usize) -> Self {
        Self { out: Vec::new(), limit }
    }
}

impl Sink for BoundedVecSink {
    fn write_all(&mut self, data: &[u8]) -> Result<(), IoError> {
        if self.out.len().saturating_add(data.len()) > self.limit {
            // Accept up to limit and signal truncation cleanly.
            let take = self.limit.saturating_sub(self.out.len());
            self.out.extend_from_slice(&data[..take]);
            return Err(IoError("member limit reached"));
        }
        self.out.extend_from_slice(data);
        Ok(())
    }
}

fn lower_ext(name: &[u8]) -> Option<[u8; 8]> {
    let base = name.rsplit(|b| *b == b'/').next().unwrap_or(name);
    let dot = base.iter().rposition(|b| *b == b'.')?;
    let ext = &base[dot + 1..];
    if ext.is_empty() || ext.len() > 8 {
        return None;
    }
    let mut buf = [0u8; 8];
    for (dst, src) in buf[..ext.len()].iter_mut().zip(ext) {
        *dst = src.to_ascii_lowercase();
    }
    Some(buf)
}

fn ext_slice(name: &[u8]) -> &[u8] {
    let base = name.rsplit(|b| *b == b'/').next().unwrap_or(name);
    match base.iter().rposition(|b| *b == b'.') {
        Some(dot) => &base[dot + 1..],
        None => &[],
    }
}

pub fn format_from_extension(name: &[u8]) -> Option<OfficeFormat> {
    let _ = lower_ext(name)?;
    let ext = ext_slice(name);
    if ext.eq_ignore_ascii_case(b"docx") {
        Some(OfficeFormat::Docx)
    } else if ext.eq_ignore_ascii_case(b"xlsx") {
        Some(OfficeFormat::Xlsx)
    } else if ext.eq_ignore_ascii_case(b"pptx") {
        Some(OfficeFormat::Pptx)
    } else if ext.eq_ignore_ascii_case(b"odt") {
        Some(OfficeFormat::Odt)
    } else if ext.eq_ignore_ascii_case(b"ods") {
        Some(OfficeFormat::Ods)
    } else if ext.eq_ignore_ascii_case(b"odp") {
        Some(OfficeFormat::Odp)
    } else {
        None
    }
}

fn read_member(archive: &Archive<&[u8]>, path: &str) -> Option<(Vec<u8>, bool)> {
    let idx = archive
        .entries()
        .iter()
        .position(|e| e.safe && !e.is_dir() && e.path == path)?;
    let mut sink = BoundedVecSink::new(MAX_MEMBER_BYTES);
    match archive.extract(idx, &mut sink, &mut no_progress) {
        Ok(_) => Some((sink.out, false)),
        Err(_) if !sink.out.is_empty() => Some((sink.out, true)),
        Err(_) => None,
    }
}

fn detect_format_from_archive(name: &[u8], archive: &Archive<&[u8]>) -> Option<OfficeFormat> {
    let has = |p: &str| archive.entries().iter().any(|e| e.safe && e.path == p);
    if has("word/document.xml") {
        return Some(OfficeFormat::Docx);
    }
    if has("xl/workbook.xml") || has("xl/sharedStrings.xml") || has("xl/worksheets/sheet1.xml") {
        return Some(OfficeFormat::Xlsx);
    }
    if has("ppt/presentation.xml") || has("ppt/slides/slide1.xml") {
        return Some(OfficeFormat::Pptx);
    }
    if let Some((mime, _)) = read_member(archive, "mimetype") {
        let m = core::str::from_utf8(&mime).unwrap_or("").trim();
        if m.contains("opendocument.text") {
            return Some(OfficeFormat::Odt);
        }
        if m.contains("opendocument.spreadsheet") {
            return Some(OfficeFormat::Ods);
        }
        if m.contains("opendocument.presentation") {
            return Some(OfficeFormat::Odp);
        }
    }
    if has("content.xml") {
        return match format_from_extension(name) {
            Some(f @ (OfficeFormat::Odt | OfficeFormat::Ods | OfficeFormat::Odp)) => Some(f),
            _ => Some(OfficeFormat::Odt),
        };
    }
    format_from_extension(name)
}

/// Extracts a bounded preview and searchable text from an Office container (`DOCX/XLSX/PPTX/ODT/ODS/ODP`).
pub fn extract_preview(name: &[u8], bytes: &[u8]) -> Option<OfficePreview> {
    if bytes.len() < 22 {
        return None;
    }
    let archive = Archive::open(bytes).ok()?;
    if archive.format() != Format::Zip {
        return None;
    }
    let format = detect_format_from_archive(name, &archive)?;
    let (title, author) = extract_core_metadata(&archive, format);
    let mut full_text = String::new();
    let mut truncated = false;
    let mut unit_count = 0usize;

    match format {
        OfficeFormat::Docx => {
            if let Some((xml, trunc)) = read_member(&archive, "word/document.xml") {
                truncated |= trunc;
                let (paras, text, text_trunc) = extract_xml_paragraphs(&xml, &["w:p"], &["w:t", "w:delText"], MAX_EXTRACT_CHARS);
                unit_count = paras;
                full_text = text;
                truncated |= text_trunc;
            }
        }
        OfficeFormat::Xlsx => {
            let shared = read_member(&archive, "xl/sharedStrings.xml")
                .map(|(xml, trunc)| {
                    truncated |= trunc;
                    extract_xlsx_shared_strings(&xml)
                })
                .unwrap_or_default();
            let sheet_names = read_member(&archive, "xl/workbook.xml")
                .map(|(xml, _)| extract_xlsx_sheet_names(&xml))
                .unwrap_or_default();
            let mut sheet_paths: Vec<(usize, &str)> = archive
                .entries()
                .iter()
                .filter(|e| e.safe && !e.is_dir() && e.path.starts_with("xl/worksheets/sheet") && e.path.ends_with(".xml"))
                .filter_map(|e| {
                    let num_str = e.path.strip_prefix("xl/worksheets/sheet")?.strip_suffix(".xml")?;
                    let num = num_str.parse::<usize>().ok()?;
                    Some((num, e.path.as_str()))
                })
                .collect();
            sheet_paths.sort_by_key(|(n, _)| *n);
            unit_count = sheet_paths.len().max(sheet_names.len());
            for (idx, (_, path)) in sheet_paths.iter().take(8).enumerate() {
                if let Some((xml, trunc)) = read_member(&archive, path) {
                    truncated |= trunc;
                    let sname = sheet_names.get(idx).map(|s| s.as_str()).unwrap_or(*path);
                    push_capped(&mut full_text, &format!("[Sheet: {}]", sname), &mut truncated);
                    extract_xlsx_sheet_cells(&xml, &shared, &mut full_text, &mut truncated);
                }
            }
            if full_text.is_empty() && !shared.is_empty() {
                for s in &shared {
                    push_capped(&mut full_text, s, &mut truncated);
                }
            }
        }
        OfficeFormat::Pptx => {
            let mut slide_paths: Vec<(usize, &str)> = archive
                .entries()
                .iter()
                .filter(|e| e.safe && !e.is_dir() && e.path.starts_with("ppt/slides/slide") && e.path.ends_with(".xml"))
                .filter_map(|e| {
                    let num_str = e.path.strip_prefix("ppt/slides/slide")?.strip_suffix(".xml")?;
                    let num = num_str.parse::<usize>().ok()?;
                    Some((num, e.path.as_str()))
                })
                .collect();
            slide_paths.sort_by_key(|(n, _)| *n);
            unit_count = slide_paths.len();
            for (num, path) in slide_paths.iter().take(32) {
                if let Some((xml, trunc)) = read_member(&archive, path) {
                    truncated |= trunc;
                    let (_, slide_text, t_trunc) = extract_xml_paragraphs(&xml, &["a:p"], &["a:t"], 2048);
                    truncated |= t_trunc;
                    if !slide_text.is_empty() {
                        push_capped(&mut full_text, &format!("Slide {}:", num), &mut truncated);
                        push_capped(&mut full_text, &slide_text, &mut truncated);
                    }
                }
            }
        }
        OfficeFormat::Odt | OfficeFormat::Ods | OfficeFormat::Odp => {
            if let Some((xml, trunc)) = read_member(&archive, "content.xml") {
                truncated |= trunc;
                let unit_tag = match format {
                    OfficeFormat::Odt => &["text:p", "text:h"][..],
                    OfficeFormat::Ods => &["table:table"][..],
                    OfficeFormat::Odp => &["draw:page"][..],
                    _ => &["text:p"][..],
                };
                let (units, text, text_trunc) = extract_xml_paragraphs(
                    &xml,
                    unit_tag,
                    &["text:p", "text:h", "text:span"],
                    MAX_EXTRACT_CHARS,
                );
                unit_count = units;
                full_text = text;
                truncated |= text_trunc;
            }
        }
    }

    let snippet = build_snippet(&full_text);
    Some(OfficePreview {
        format,
        title,
        author,
        unit_label: format.unit_label(),
        unit_count,
        snippet,
        full_text,
        truncated,
    })
}

/// Extracts plain searchable text from an Office document.
pub fn extract_text(name: &[u8], bytes: &[u8]) -> Option<String> {
    let preview = extract_preview(name, bytes)?;
    let mut out = String::new();
    if !preview.title.is_empty() {
        out.push_str(&preview.title);
        out.push('\n');
    }
    if !preview.author.is_empty() {
        out.push_str(&preview.author);
        out.push('\n');
    }
    out.push_str(&preview.full_text);
    Some(out)
}

fn push_capped(dst: &mut String, piece: &str, truncated: &mut bool) {
    let trimmed = piece.trim();
    if trimmed.is_empty() {
        return;
    }
    if dst.len() >= MAX_EXTRACT_CHARS {
        *truncated = true;
        return;
    }
    if !dst.is_empty() {
        dst.push('\n');
    }
    let avail = MAX_EXTRACT_CHARS - dst.len();
    if trimmed.len() <= avail {
        dst.push_str(trimmed);
    } else {
        let mut cut = avail;
        while cut > 0 && !trimmed.is_char_boundary(cut) {
            cut -= 1;
        }
        dst.push_str(&trimmed[..cut]);
        *truncated = true;
    }
}

fn build_snippet(full_text: &str) -> Vec<String> {
    let mut lines = Vec::new();
    for raw in full_text.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut line = String::new();
        for (idx, ch) in trimmed.chars().enumerate() {
            if idx >= MAX_LINE_CHARS {
                line.push_str("...");
                break;
            }
            line.push(ch);
        }
        lines.push(line);
        if lines.len() >= MAX_SNIPPET_LINES {
            break;
        }
    }
    lines
}

fn extract_core_metadata(archive: &Archive<&[u8]>, format: OfficeFormat) -> (String, String) {
    let meta_path = match format {
        OfficeFormat::Docx | OfficeFormat::Xlsx | OfficeFormat::Pptx => "docProps/core.xml",
        OfficeFormat::Odt | OfficeFormat::Ods | OfficeFormat::Odp => "meta.xml",
    };
    let Some((xml, _)) = read_member(archive, meta_path) else {
        return (String::new(), String::new());
    };
    let title = extract_first_tag_text(&xml, "dc:title").unwrap_or_default();
    let author = extract_first_tag_text(&xml, "dc:creator")
        .or_else(|| extract_first_tag_text(&xml, "meta:initial-creator"))
        .unwrap_or_default();
    (title, author)
}

fn decode_xml_entities(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';') {
            if semi <= 10 {
                let ent = &after[..semi];
                let ch = match ent {
                    "amp" => Some('&'),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                        u32::from_str_radix(&ent[2..], 16).ok().and_then(char::from_u32)
                    }
                    _ if ent.starts_with('#') => ent[1..].parse::<u32>().ok().and_then(char::from_u32),
                    _ => None,
                };
                if let Some(c) = ch {
                    out.push(c);
                    rest = &after[semi + 1..];
                    continue;
                }
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

fn tag_name(token: &str) -> (&str, bool, bool) {
    let t = token.trim();
    if let Some(name) = t.strip_prefix('/') {
        let end = name.find(|c: char| c.is_ascii_whitespace()).unwrap_or(name.len());
        (&name[..end], true, false)
    } else {
        let self_closing = t.ends_with('/');
        let clean = if self_closing { &t[..t.len() - 1] } else { t };
        let end = clean.find(|c: char| c.is_ascii_whitespace()).unwrap_or(clean.len());
        (&clean[..end], false, self_closing)
    }
}

fn attr_value<'a>(token: &'a str, attr: &str) -> Option<String> {
    let needle_dq = format!("{}=\"", attr);
    if let Some(pos) = token.find(&needle_dq) {
        let val = &token[pos + needle_dq.len()..];
        if let Some(end) = val.find('"') {
            return Some(decode_xml_entities(&val[..end]));
        }
    }
    let needle_sq = format!("{}='", attr);
    if let Some(pos) = token.find(&needle_sq) {
        let val = &token[pos + needle_sq.len()..];
        if let Some(end) = val.find('\'') {
            return Some(decode_xml_entities(&val[..end]));
        }
    }
    None
}

fn extract_first_tag_text(xml: &[u8], wanted: &str) -> Option<String> {
    let s = core::str::from_utf8(xml).ok()?;
    let mut pos = 0usize;
    let mut inside = false;
    let mut buf = String::new();
    while let Some(lt) = s[pos..].find('<') {
        if inside {
            buf.push_str(&s[pos..pos + lt]);
        }
        let start = pos + lt + 1;
        let Some(gt) = s[start..].find('>') else { break };
        let token = &s[start..start + gt];
        pos = start + gt + 1;
        if token.starts_with('?') || token.starts_with('!') {
            continue;
        }
        let (name, closing, self_closing) = tag_name(token);
        if name == wanted {
            if !closing && !self_closing {
                inside = true;
                buf.clear();
            } else if closing && inside {
                let cleaned = decode_xml_entities(buf.trim());
                if !cleaned.is_empty() {
                    return Some(cleaned);
                }
                inside = false;
            }
        }
    }
    None
}

fn extract_xml_paragraphs(
    xml: &[u8],
    unit_tags: &[&str],
    text_tags: &[&str],
    max_chars: usize,
) -> (usize, String, bool) {
    let Ok(s) = core::str::from_utf8(xml) else {
        return (0, String::new(), false);
    };
    let mut out = String::new();
    let mut unit_count = 0usize;
    let mut truncated = false;
    let mut text_depth = 0usize;
    let mut para_buf = String::new();
    let mut pos = 0usize;

    while let Some(lt) = s[pos..].find('<') {
        if text_depth > 0 && lt > 0 {
            para_buf.push_str(&s[pos..pos + lt]);
        }
        let start = pos + lt + 1;
        let Some(gt) = s[start..].find('>') else { break };
        let token = &s[start..start + gt];
        pos = start + gt + 1;
        if token.starts_with('?') || token.starts_with('!') {
            continue;
        }
        let (name, closing, self_closing) = tag_name(token);
        if !closing && unit_tags.contains(&name) {
            unit_count += 1;
        }
        if text_tags.contains(&name) {
            if closing {
                text_depth = text_depth.saturating_sub(1);
                if text_depth == 0 {
                    let decoded = decode_xml_entities(para_buf.trim());
                    para_buf.clear();
                    if !decoded.is_empty() {
                        if out.len() >= max_chars {
                            truncated = true;
                            break;
                        }
                        if !out.is_empty() {
                            out.push('\n');
                        }
                        let avail = max_chars - out.len();
                        if decoded.len() <= avail {
                            out.push_str(&decoded);
                        } else {
                            let mut cut = avail;
                            while cut > 0 && !decoded.is_char_boundary(cut) {
                                cut -= 1;
                            }
                            out.push_str(&decoded[..cut]);
                            truncated = true;
                            break;
                        }
                    }
                } else {
                    para_buf.push(' ');
                }
            } else if !self_closing {
                if text_depth > 0 && !para_buf.is_empty() && !para_buf.ends_with(' ') {
                    para_buf.push(' ');
                }
                text_depth += 1;
            }
        } else if !closing && (name == "w:tab" || name == "text:tab") && text_depth > 0 {
            para_buf.push('\t');
        } else if !closing && (name == "w:br" || name == "text:line-break") && text_depth > 0 {
            para_buf.push(' ');
        }
    }
    (unit_count, out, truncated)
}

fn extract_xlsx_shared_strings(xml: &[u8]) -> Vec<String> {
    let Ok(s) = core::str::from_utf8(xml) else {
        return Vec::new();
    };
    let mut list = Vec::new();
    let mut in_si = false;
    let mut in_t = false;
    let mut cur = String::new();
    let mut pos = 0usize;
    while let Some(lt) = s[pos..].find('<') {
        if in_t && lt > 0 {
            cur.push_str(&s[pos..pos + lt]);
        }
        let start = pos + lt + 1;
        let Some(gt) = s[start..].find('>') else { break };
        let token = &s[start..start + gt];
        pos = start + gt + 1;
        if token.starts_with('?') || token.starts_with('!') {
            continue;
        }
        let (name, closing, self_closing) = tag_name(token);
        if name == "si" {
            if !closing && !self_closing {
                in_si = true;
                cur.clear();
            } else if closing {
                in_si = false;
                list.push(decode_xml_entities(&cur));
                cur.clear();
                if list.len() >= 4096 {
                    break;
                }
            }
        } else if in_si && name == "t" {
            if !closing && !self_closing {
                in_t = true;
            } else if closing {
                in_t = false;
            }
        }
    }
    list
}

fn extract_xlsx_sheet_names(xml: &[u8]) -> Vec<String> {
    let Ok(s) = core::str::from_utf8(xml) else {
        return Vec::new();
    };
    let mut names = Vec::new();
    let mut pos = 0usize;
    while let Some(lt) = s[pos..].find('<') {
        let start = pos + lt + 1;
        let Some(gt) = s[start..].find('>') else { break };
        let token = &s[start..start + gt];
        pos = start + gt + 1;
        let (name, closing, _) = tag_name(token);
        if !closing && name == "sheet" {
            if let Some(n) = attr_value(token, "name") {
                names.push(n);
            }
        }
    }
    names
}

fn extract_xlsx_sheet_cells(
    xml: &[u8],
    shared: &[String],
    out: &mut String,
    truncated: &mut bool,
) {
    let Ok(s) = core::str::from_utf8(xml) else {
        return;
    };
    let mut pos = 0usize;
    let mut row_buf = String::new();
    let mut in_row = false;
    let mut cell_is_shared = false;
    let mut cell_inline = false;
    let mut in_val = false;
    let mut val_buf = String::new();
    let mut rows_done = 0usize;

    while let Some(lt) = s[pos..].find('<') {
        if in_val && lt > 0 {
            val_buf.push_str(&s[pos..pos + lt]);
        }
        let start = pos + lt + 1;
        let Some(gt) = s[start..].find('>') else { break };
        let token = &s[start..start + gt];
        pos = start + gt + 1;
        if token.starts_with('?') || token.starts_with('!') {
            continue;
        }
        let (name, closing, self_closing) = tag_name(token);
        match name {
            "row" if !closing && !self_closing => {
                in_row = true;
                row_buf.clear();
            }
            "row" if closing && in_row => {
                in_row = false;
                if !row_buf.is_empty() {
                    push_capped(out, &row_buf, truncated);
                    rows_done += 1;
                    if rows_done >= 32 || *truncated {
                        break;
                    }
                }
            }
            "c" if in_row && !closing => {
                let t_attr = attr_value(token, "t");
                cell_is_shared = t_attr.as_deref() == Some("s");
                cell_inline = t_attr.as_deref() == Some("inlineStr");
            }
            "c" if closing => {
                cell_is_shared = false;
                cell_inline = false;
            }
            "v" | "t" if in_row && (!closing && !self_closing) => {
                if name == "v" || cell_inline {
                    in_val = true;
                    val_buf.clear();
                }
            }
            "v" | "t" if closing && in_val => {
                in_val = false;
                let resolved = if cell_is_shared && name == "v" {
                    val_buf
                        .trim()
                        .parse::<usize>()
                        .ok()
                        .and_then(|i| shared.get(i).cloned())
                        .unwrap_or_default()
                } else {
                    decode_xml_entities(val_buf.trim())
                };
                if !resolved.is_empty() {
                    if !row_buf.is_empty() {
                        row_buf.push_str(" | ");
                    }
                    row_buf.push_str(&resolved);
                }
                val_buf.clear();
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sex_archive::{ArchiveBuilder, OutputFormat};

    fn make_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut builder = ArchiveBuilder::new(OutputFormat::Zip);
        for (path, data) in files {
            builder.add_file(path, data.len() as u64, 0, *data).unwrap();
        }
        builder.write(&mut out, &mut no_progress).unwrap();
        out
    }

    #[test]
    fn extracts_docx_metadata_and_paragraphs() {
        let bytes = make_zip(&[
            ("docProps/core.xml", b"<cp:coreProperties><dc:title>Q4 Roadmap</dc:title><dc:creator>Ada</dc:creator></cp:coreProperties>"),
            ("word/document.xml", b"<w:document><w:body><w:p><w:r><w:t>Hello &amp; Welcome</w:t></w:r></w:p><w:p><w:r><w:t>Second paragraph</w:t></w:r></w:p></w:body></w:document>"),
        ]);
        let prev = extract_preview(b"plan.docx", &bytes).expect("docx preview");
        assert_eq!(prev.format, OfficeFormat::Docx);
        assert_eq!(prev.title, "Q4 Roadmap");
        assert_eq!(prev.author, "Ada");
        assert_eq!(prev.unit_count, 2);
        assert!(prev.full_text.contains("Hello & Welcome"));
        assert!(prev.full_text.contains("Second paragraph"));
    }

    #[test]
    fn extracts_xlsx_sheets_and_shared_strings() {
        let bytes = make_zip(&[
            ("xl/workbook.xml", b"<workbook><sheets><sheet name=\"Budget\" sheetId=\"1\"/></sheets></workbook>"),
            ("xl/sharedStrings.xml", b"<sst><si><t>Item</t></si><si><t>Cost</t></si><si><t>SSD</t></si></sst>"),
            ("xl/worksheets/sheet1.xml", b"<worksheet><sheetData><row><c t=\"s\"><v>0</v></c><c t=\"s\"><v>1</v></c></row><row><c t=\"s\"><v>2</v></c><c><v>199</v></c></row></sheetData></worksheet>"),
        ]);
        let prev = extract_preview(b"sheet.xlsx", &bytes).expect("xlsx preview");
        assert_eq!(prev.format, OfficeFormat::Xlsx);
        assert_eq!(prev.unit_count, 1);
        assert!(prev.full_text.contains("[Sheet: Budget]"));
        assert!(prev.full_text.contains("Item | Cost"));
        assert!(prev.full_text.contains("SSD | 199"));
    }

    #[test]
    fn extracts_pptx_slides() {
        let bytes = make_zip(&[
            ("ppt/presentation.xml", b"<p:presentation/>"),
            ("ppt/slides/slide1.xml", b"<p:sld><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Keynote Title</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"),
            ("ppt/slides/slide2.xml", b"<p:sld><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Slide Two Detail</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"),
        ]);
        let prev = extract_preview(b"deck.pptx", &bytes).expect("pptx preview");
        assert_eq!(prev.format, OfficeFormat::Pptx);
        assert_eq!(prev.unit_count, 2);
        assert!(prev.full_text.contains("Keynote Title"));
        assert!(prev.full_text.contains("Slide Two Detail"));
    }

    #[test]
    fn extracts_odt_document() {
        let bytes = make_zip(&[
            ("mimetype", b"application/vnd.oasis.opendocument.text"),
            ("meta.xml", b"<office:document-meta><office:meta><dc:title>Design Spec</dc:title></office:meta></office:document-meta>"),
            ("content.xml", b"<office:document-content><office:body><office:text><text:h>Overview</text:h><text:p>OpenDocument body line.</text:p></office:text></office:body></office:document-content>"),
        ]);
        let prev = extract_preview(b"spec.odt", &bytes).expect("odt preview");
        assert_eq!(prev.format, OfficeFormat::Odt);
        assert_eq!(prev.title, "Design Spec");
        assert!(prev.full_text.contains("Overview"));
        assert!(prev.full_text.contains("OpenDocument body line."));
    }

    #[test]
    fn rejects_corrupt_or_non_office_bytes() {
        assert!(extract_preview(b"broken.docx", b"not a zip file").is_none());
        let plain_zip = make_zip(&[("readme.txt", b"just a normal zip")]);
        assert!(extract_preview(b"archive.zip", &plain_zip).is_none());
    }

    #[test]
    fn zip_bomb_member_truncates_cleanly_without_oom_or_panic() {
        // Construct a DOCX member exceeding MAX_MEMBER_BYTES (1 MiB) to simulate an oversized bomb payload.
        let mut oversized = alloc::vec::Vec::with_capacity(MAX_MEMBER_BYTES + 65_536);
        oversized.extend_from_slice(b"<w:document><w:body><w:p><w:r><w:t>");
        oversized.resize(MAX_MEMBER_BYTES + 32_768, b'A');
        oversized.extend_from_slice(b"</w:t></w:r></w:p></w:body></w:document>");
        let zip = make_zip(&[("word/document.xml", &oversized)]);

        // Archive parsing & extraction stay bounded within MAX_MEMBER_BYTES + MAX_EXTRACT_CHARS.
        let prev = extract_preview(b"bomb.docx", &zip).expect("bounded docx extraction");
        assert_eq!(prev.format, OfficeFormat::Docx);
        assert!(prev.truncated);
        assert!(prev.full_text.len() <= MAX_EXTRACT_CHARS);
    }
}
