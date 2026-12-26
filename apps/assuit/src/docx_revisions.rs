// SPDX-License-Identifier: GPL-3.0-only
//! Hardened OOXML tracked-changes and comments verification, validation, and selftest
//! helpers for Assuit (megawave 6 P10 slice 4).
//!
//! All live document editing goes directly through WordCraft (`wordcraft_engine`) in
//! [`crate::book::Book`]. This module adds:
//! - bounded pre-open safety checks against zip bombs and DTD/billion-laughs XML payloads,
//! - comment text validation rejecting illegal XML 1.0 control characters,
//! - direct OOXML package auditing (`word/document.xml`, `word/comments.xml`,
//!   `[Content_Types].xml`, `word/_rels/document.xml.rels`),
//! - [`run_docx_revisions_selftest`] for both `assuit --docx-revisions-selftest` (x17) and
//!   host unit tests.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Cursor, Read};

const W_NS: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
const R_NS: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const W15_NS: &str = "http://schemas.microsoft.com/office/word/2012/wordml";
const CT_COMMENTS: &str =
    "application/vnd.openxmlformats-officedocument.wordprocessingml.comments+xml";
const REL_COMMENTS: &str =
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/comments";

/// Upper bound on ZIP entries inspected in a `.docx` package.
pub const MAX_DOCX_ENTRIES: usize = 2_000;
/// Upper bound on uncompressed bytes read from any single XML part (32 MiB).
pub const MAX_PART_BYTES: u64 = 32 * 1024 * 1024;
/// Upper bound on total uncompressed bytes read across a `.docx` package (128 MiB).
pub const MAX_TOTAL_BYTES: u64 = 128 * 1024 * 1024;
/// Upper bound on XML nodes parsed per part.
pub const MAX_XML_NODES: u32 = 1_000_000;
/// Upper bound on XML element nesting depth checked iteratively before parsing.
pub const MAX_XML_DEPTH: usize = 256;
/// Upper bound on characters in a comment created or edited through Assuit.
pub const MAX_COMMENT_CHARS: usize = 4_000;

const OLE2_MAGIC: [u8; 8] = [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];
const ZIP_MAGIC: [u8; 4] = *b"PK\x03\x04";

/// Returns `true` when `name` has an OOXML WordprocessingML extension.
pub fn is_ooxml_word_ext(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [".docx", ".docm", ".dotx", ".dotm"].iter().any(|e| lower.ends_with(e))
}

/// Returns `true` when `bytes` should be validated as an OOXML ZIP package.
/// Covers `.docx`/`.docm`/`.dotx`/`.dotm` whenever not OLE2/CFB, and any non-ODT
/// file carrying a `PK\x03\x04` header (e.g. misnamed `.doc`/`.dot` or unknown extension).
pub fn should_validate_ooxml_bytes(name: &str, bytes: &[u8]) -> bool {
    if bytes.starts_with(&OLE2_MAGIC) {
        return false;
    }
    if is_ooxml_word_ext(name) {
        return true;
    }
    !name.to_ascii_lowercase().ends_with(".odt") && bytes.starts_with(&ZIP_MAGIC)
}

/// Read up to `max_bytes` from `path` without allocating unbounded memory for oversized files.
pub fn read_file_bounded(path: &str, max_bytes: u64) -> Result<Vec<u8>, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("Could not open {path}: {e}"))?;
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("Could not read {path}: {e}"))?;
    if buf.len() as u64 > max_bytes {
        return Err(format!("{path} exceeds maximum supported size ({max_bytes} bytes)"));
    }
    Ok(buf)
}

/// Validate user-supplied comment text before passing it to WordCraft so empty strings,
/// oversized payloads, and illegal XML 1.0 control characters are rejected up front.
pub fn validate_comment_text(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Comment text cannot be empty".into());
    }
    let count = trimmed.chars().count();
    if count > MAX_COMMENT_CHARS {
        return Err(format!("Comment text exceeds {MAX_COMMENT_CHARS} characters"));
    }
    if trimmed.chars().any(|c| !xml_10_char_ok(c)) {
        return Err("Comment text contains an illegal XML control character".into());
    }
    Ok(trimmed.to_string())
}

#[inline]
const fn xml_10_char_ok(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r' | '\u{20}'..='\u{D7FF}' | '\u{E000}'..='\u{FFFD}' | '\u{10000}'..='\u{10FFFF}')
}

/// Strictly escape text or attribute values for XML 1.0 output.
pub fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c if xml_10_char_ok(c) => out.push(c),
            _ => {}
        }
    }
    out
}

/// Reject XML bytes containing a DTD declaration (`<!DOCTYPE` / `<!ENTITY`) to prevent
/// billion-laughs entity expansion or XXE regardless of parser settings.
/// Handles UTF-8/ASCII as well as UTF-16LE and UTF-16BE (with or without BOM).
pub fn reject_dtd_payload(xml: &[u8], part_name: &str) -> Result<(), String> {
    let has_forbidden = |ascii: &[u8]| {
        contains_subslice(ascii, b"<!doctype") || contains_subslice(ascii, b"<!entity")
    };
    let lower = xml.to_ascii_lowercase();
    if has_forbidden(&lower) {
        return Err(format!("{part_name} contains a forbidden DTD/ENTITY declaration"));
    }
    if let Some(rest) = xml.strip_prefix(&[0xFF, 0xFE]) {
        let folded = fold_utf16_ascii_lower(rest, true);
        if has_forbidden(&folded) {
            return Err(format!("{part_name} contains a forbidden UTF-16LE DTD/ENTITY declaration"));
        }
    } else if let Some(rest) = xml.strip_prefix(&[0xFE, 0xFF]) {
        let folded = fold_utf16_ascii_lower(rest, false);
        if has_forbidden(&folded) {
            return Err(format!("{part_name} contains a forbidden UTF-16BE DTD/ENTITY declaration"));
        }
    } else if xml.len() >= 4 && (contains_subslice(xml, b"<\0!\0") || contains_subslice(xml, b"\0<\0!")) {
        let le = fold_utf16_ascii_lower(xml, true);
        let be = fold_utf16_ascii_lower(xml, false);
        if has_forbidden(&le) || has_forbidden(&be) {
            return Err(format!("{part_name} contains a forbidden UTF-16 DTD/ENTITY declaration"));
        }
    }
    Ok(())
}

fn fold_utf16_ascii_lower(bytes: &[u8], little_endian: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let unit = if little_endian {
            u16::from_le_bytes([pair[0], pair[1]])
        } else {
            u16::from_be_bytes([pair[0], pair[1]])
        };
        if unit < 0x80 {
            out.push((unit as u8).to_ascii_lowercase());
        } else {
            out.push(b'?');
        }
    }
    out
}

fn is_xml_part(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".xml") || lower.ends_with(".rels")
}

fn normalize_part_name(raw: &str) -> Result<String, String> {
    let normalized = raw.replace('\\', "/");
    let trimmed = normalized.trim_start_matches('/');
    if trimmed.is_empty() || trimmed.len() > 512 {
        return Err(format!("invalid docx part name: {raw}"));
    }
    if trimmed.split('/').any(|seg| seg == "..") {
        return Err(format!("invalid docx part path traversal: {raw}"));
    }
    Ok(trimmed.to_string())
}

fn decode_xml_text(bytes: &[u8], part_name: &str) -> Result<String, String> {
    if let Some(rest) = bytes.strip_prefix(&[0xFF, 0xFE]) {
        if rest.len() % 2 != 0 {
            return Err(format!("{part_name} has truncated UTF-16LE data"));
        }
        let units = rest.chunks_exact(2).map(|p| u16::from_le_bytes([p[0], p[1]]));
        return char::decode_utf16(units)
            .collect::<Result<String, _>>()
            .map_err(|e| format!("{part_name} is not valid UTF-16LE: {e}"));
    }
    if let Some(rest) = bytes.strip_prefix(&[0xFE, 0xFF]) {
        if rest.len() % 2 != 0 {
            return Err(format!("{part_name} has truncated UTF-16BE data"));
        }
        let units = rest.chunks_exact(2).map(|p| u16::from_be_bytes([p[0], p[1]]));
        return char::decode_utf16(units)
            .collect::<Result<String, _>>()
            .map_err(|e| format!("{part_name} is not valid UTF-16BE: {e}"));
    }
    std::str::from_utf8(bytes)
        .map(|s| s.trim_start_matches('\u{feff}').to_string())
        .map_err(|e| format!("{part_name} is not valid UTF-8: {e}"))
}

/// Iteratively verify XML element nesting depth stays within `max_depth` before invoking
/// `roxmltree`, preventing deep-nesting stack overflows.
fn check_xml_depth(text: &str, part_name: &str, max_depth: usize) -> Result<(), String> {
    let b = text.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;
    while i < b.len() {
        if b[i] != b'<' {
            i += 1;
            continue;
        }
        if b[i..].starts_with(b"<!--") {
            match b[i + 4..].windows(3).position(|w| w == b"-->") {
                Some(end) => i += 4 + end + 3,
                None => return Err(format!("unterminated XML comment in {part_name}")),
            }
            continue;
        }
        if b[i..].starts_with(b"<![CDATA[") {
            match b[i + 9..].windows(3).position(|w| w == b"]]>") {
                Some(end) => i += 9 + end + 3,
                None => return Err(format!("unterminated CDATA section in {part_name}")),
            }
            continue;
        }
        if b[i..].starts_with(b"<?") {
            match b[i + 2..].windows(2).position(|w| w == b"?>") {
                Some(end) => i += 2 + end + 2,
                None => return Err(format!("unterminated processing instruction in {part_name}")),
            }
            continue;
        }
        let closing = b.get(i + 1) == Some(&b'/');
        let mut j = i + if closing { 2 } else { 1 };
        let mut quote: Option<u8> = None;
        let mut last_non_ws = b' ';
        while j < b.len() {
            let c = b[j];
            if let Some(q) = quote {
                if c == q {
                    quote = None;
                }
            } else if c == b'"' || c == b'\'' {
                quote = Some(c);
            } else if c == b'>' {
                break;
            } else if !c.is_ascii_whitespace() {
                last_non_ws = c;
            }
            j += 1;
        }
        if j >= b.len() {
            return Err(format!("unterminated XML tag in {part_name}"));
        }
        if closing {
            depth = depth.saturating_sub(1);
        } else if last_non_ws != b'/' {
            depth += 1;
            if depth > max_depth {
                return Err(format!("{part_name} exceeds max XML depth ({max_depth})"));
            }
        }
        i = j + 1;
    }
    Ok(())
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

/// Bounded read of every entry inside a `.docx` archive, enforcing zip-bomb and DTD caps.
pub fn read_docx_parts_bounded(bytes: &[u8]) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let mut archive =
        zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e| format!("invalid zip archive: {e}"))?;
    if archive.len() > MAX_DOCX_ENTRIES {
        return Err(format!("docx exceeds max entry count ({MAX_DOCX_ENTRIES})"));
    }
    let mut parts = BTreeMap::new();
    let mut seen_lower = BTreeSet::new();
    let mut total: u64 = 0;
    for i in 0..archive.len() {
        let entry = archive.by_index(i).map_err(|e| format!("zip entry {i}: {e}"))?;
        if entry.is_dir() {
            continue;
        }
        let name = normalize_part_name(entry.name())?;
        if !seen_lower.insert(name.to_ascii_lowercase()) {
            return Err(format!("duplicate docx zip entry: {name}"));
        }
        let limit = MAX_PART_BYTES.min(MAX_TOTAL_BYTES.saturating_sub(total));
        let mut buf = Vec::new();
        entry
            .take(limit.saturating_add(1))
            .read_to_end(&mut buf)
            .map_err(|e| format!("reading {name}: {e}"))?;
        if buf.len() as u64 > limit {
            return Err(format!("docx part {name} exceeds uncompressed size limit"));
        }
        total = total.saturating_add(buf.len() as u64);
        if is_xml_part(&name) {
            reject_dtd_payload(&buf, &name)?;
        }
        parts.insert(name, buf);
    }
    Ok(parts)
}

/// Validate a `.docx` file's ZIP and XML safety limits before handing it to WordCraft.
pub fn validate_docx_bytes(bytes: &[u8]) -> Result<(), String> {
    let parts = read_docx_parts_bounded(bytes)?;
    if !parts.keys().any(|k| k.eq_ignore_ascii_case("word/document.xml")) {
        return Err("missing word/document.xml".into());
    }
    for (name, data) in &parts {
        if is_xml_part(name) {
            let text = decode_xml_text(data, name)?;
            check_xml_depth(&text, name, MAX_XML_DEPTH)?;
            parse_xml(&text, name)?;
        }
    }
    Ok(())
}

fn parse_xml<'a>(text: &'a str, part_name: &str) -> Result<roxmltree::Document<'a>, String> {
    roxmltree::Document::parse_with_options(
        text,
        roxmltree::ParsingOptions {
            allow_dtd: false,
            nodes_limit: MAX_XML_NODES,
            ..Default::default()
        },
    )
    .map_err(|e| format!("invalid XML in {part_name}: {e}"))
}

fn is_w(n: &roxmltree::Node, name: &str) -> bool {
    n.is_element() && n.tag_name().namespace() == Some(W_NS) && n.tag_name().name() == name
}

fn wattr<'a>(n: &roxmltree::Node<'a, 'a>, name: &str) -> Option<&'a str> {
    n.attribute((W_NS, name))
}

/// Summary of tracked changes and comments inspected straight from a `.docx` package.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PackageAudit {
    pub track_revisions: bool,
    pub ins_count: usize,
    pub del_count: usize,
    pub rpr_change_count: usize,
    pub ppr_change_count: usize,
    pub inserted_text: Vec<String>,
    pub deleted_text: Vec<String>,
    pub authors: BTreeSet<String>,
    pub unique_rev_ids: usize,
    pub comments_part_wired: bool,
    pub comments: Vec<AuditedComment>,
    pub range_starts: usize,
    pub range_ends: usize,
    pub references: usize,
    pub resolved_count: usize,
    pub reply_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuditedComment {
    pub id: String,
    pub author: String,
    pub date: String,
    pub initials: String,
    pub text: String,
}

/// Audit tracked changes, comments, and OOXML relationship/content-type integrity directly
/// from raw `.docx` bytes (independent of WordCraft's internal model).
pub fn audit_docx_package(bytes: &[u8]) -> Result<PackageAudit, String> {
    let parts = read_docx_parts_bounded(bytes)?;
    let doc_bytes = parts.get("word/document.xml").ok_or("missing word/document.xml")?;
    let doc_str = std::str::from_utf8(doc_bytes).map_err(|e| e.to_string())?;
    let doc = parse_xml(doc_str.trim_start_matches('\u{feff}'), "word/document.xml")?;

    let mut audit = PackageAudit::default();
    if let Some(sb) = parts.get("word/settings.xml") {
        let s = std::str::from_utf8(sb).map_err(|e| e.to_string())?;
        let sd = parse_xml(s.trim_start_matches('\u{feff}'), "word/settings.xml")?;
        audit.track_revisions = sd.descendants().any(|n| {
            is_w(&n, "trackRevisions")
                && !matches!(wattr(&n, "val"), Some("0" | "false" | "off"))
        });
    }

    let mut seen_ids = BTreeSet::new();
    for n in doc.descendants().filter(|n| n.is_element() && n.tag_name().namespace() == Some(W_NS)) {
        match n.tag_name().name() {
            "ins" => {
                audit.ins_count += 1;
                record_rev_meta(&n, &mut audit, &mut seen_ids, "w:ins")?;
                let t = direct_rev_text(&n, false);
                if !t.is_empty() {
                    audit.inserted_text.push(t);
                }
            }
            "del" => {
                audit.del_count += 1;
                record_rev_meta(&n, &mut audit, &mut seen_ids, "w:del")?;
                let t = direct_rev_text(&n, true);
                if !t.is_empty() {
                    audit.deleted_text.push(t);
                }
            }
            "rPrChange" => {
                audit.rpr_change_count += 1;
                record_rev_meta(&n, &mut audit, &mut seen_ids, "w:rPrChange")?;
            }
            "pPrChange" => {
                audit.ppr_change_count += 1;
                record_rev_meta(&n, &mut audit, &mut seen_ids, "w:pPrChange")?;
            }
            "commentRangeStart" => audit.range_starts += 1,
            "commentRangeEnd" => audit.range_ends += 1,
            "commentReference" => audit.references += 1,
            _ => {}
        }
    }
    audit.unique_rev_ids = seen_ids.len();

    if let Some(cb) = parts.get("word/comments.xml") {
        let cs = std::str::from_utf8(cb).map_err(|e| e.to_string())?;
        let cd = parse_xml(cs.trim_start_matches('\u{feff}'), "word/comments.xml")?;
        let ct_ok = parts
            .get("[Content_Types].xml")
            .and_then(|b| std::str::from_utf8(b).ok())
            .and_then(|s| parse_xml(s.trim_start_matches('\u{feff}'), "[Content_Types].xml").ok())
            .is_some_and(|d| {
                d.descendants().any(|n| {
                    n.has_tag_name("Override")
                        && n.attribute("PartName") == Some("/word/comments.xml")
                        && n.attribute("ContentType") == Some(CT_COMMENTS)
                })
            });
        let rel_ok = parts
            .get("word/_rels/document.xml.rels")
            .and_then(|b| std::str::from_utf8(b).ok())
            .and_then(|s| {
                parse_xml(s.trim_start_matches('\u{feff}'), "word/_rels/document.xml.rels").ok()
            })
            .is_some_and(|d| {
                d.descendants().any(|n| {
                    n.has_tag_name("Relationship")
                        && n.attribute("Type") == Some(REL_COMMENTS)
                        && n.attribute("Target")
                            .is_some_and(|t| t == "comments.xml" || t == "/word/comments.xml")
                })
            });
        audit.comments_part_wired = ct_ok && rel_ok;

        for c in cd.descendants().filter(|n| is_w(n, "comment")) {
            let text: String = c
                .descendants()
                .filter(|t| is_w(t, "t") || is_w(t, "tab"))
                .map(|t| if is_w(&t, "tab") { "\t" } else { t.text().unwrap_or("") })
                .collect();
            audit.comments.push(AuditedComment {
                id: wattr(&c, "id").unwrap_or("").to_string(),
                author: wattr(&c, "author").unwrap_or("").to_string(),
                date: wattr(&c, "date").unwrap_or("").to_string(),
                initials: wattr(&c, "initials").unwrap_or("").to_string(),
                text,
            });
        }
    }

    if let Some(eb) = parts.get("word/commentsExtended.xml") {
        let es = std::str::from_utf8(eb).map_err(|e| e.to_string())?;
        let ed = parse_xml(es.trim_start_matches('\u{feff}'), "word/commentsExtended.xml")?;
        for n in ed.descendants().filter(|n| {
            n.is_element() && n.tag_name().namespace() == Some(W15_NS) && n.tag_name().name() == "commentEx"
        }) {
            if matches!(n.attribute((W15_NS, "done")), Some("1" | "true")) {
                audit.resolved_count += 1;
            }
            if n.attribute((W15_NS, "paraIdParent")).is_some() {
                audit.reply_count += 1;
            }
        }
    }

    Ok(audit)
}

fn record_rev_meta(
    n: &roxmltree::Node,
    audit: &mut PackageAudit,
    seen_ids: &mut BTreeSet<String>,
    tag: &str,
) -> Result<(), String> {
    let id = wattr(n, "id").unwrap_or("").trim();
    if id.is_empty() {
        return Err(format!("{tag} is missing w:id"));
    }
    if !seen_ids.insert(id.to_string()) {
        return Err(format!("duplicate revision w:id={id} on {tag}"));
    }
    if let Some(author) = wattr(n, "author").filter(|a| !a.trim().is_empty()) {
        audit.authors.insert(author.to_string());
    }
    Ok(())
}

fn direct_rev_text(n: &roxmltree::Node, want_del: bool) -> String {
    let mut out = String::new();
    let mut stack: Vec<roxmltree::Node> = n.children().collect();
    stack.reverse();
    while let Some(c) = stack.pop() {
        if !c.is_element() || is_w(&c, "ins") || is_w(&c, "del") {
            continue;
        }
        if want_del && is_w(&c, "delText") {
            if let Some(t) = c.text() {
                out.push_str(t);
            }
        } else if !want_del && is_w(&c, "t") {
            if let Some(t) = c.text() {
                out.push_str(t);
            }
        } else {
            let kids: Vec<roxmltree::Node> = c.children().collect();
            for k in kids.into_iter().rev() {
                stack.push(k);
            }
        }
    }
    out
}

/// Summary returned by [`run_docx_revisions_selftest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelftestReport {
    pub ins: usize,
    pub del: usize,
    pub prop_changes: usize,
    pub comments: usize,
    pub xml_escaped: bool,
    pub accepted_ok: bool,
    pub rejected_ok: bool,
    pub dos_rejected: bool,
    pub bytes: usize,
}

fn zip_entries(files: &[(&str, &[u8])]) -> Result<Vec<u8>, String> {
    use std::io::Write;
    let mut zw = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let opts = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    for (name, data) in files {
        zw.start_file(*name, opts).map_err(|e| e.to_string())?;
        zw.write_all(data).map_err(|e| e.to_string())?;
    }
    zw.finish().map_err(|e| e.to_string()).map(Cursor::into_inner)
}

/// Build a synthetic `.docx` exercising tracked insertions, deletions (`w:delText`),
/// nested `w:ins`/`w:del`, `w:rPrChange`, `w:pPrChange`, multi-author comments spanning
/// runs and paragraphs, XML special characters, replies, resolved state, and DoS guards.
pub fn build_fixture_docx() -> Result<Vec<u8>, String> {
    let special_comment = xml_escape("Check & verify <tag> \"quote\" 'apos'");
    let special_author = xml_escape("Alice & Co");
    let content_types = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>
  <Override PartName="/word/comments.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.comments+xml"/>
  <Override PartName="/word/commentsExtended.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.commentsExtended+xml"/>
</Types>"#;
    let root_rels = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"#;
    let doc_rels = format!(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>
  <Relationship Id="rId2" Type="{REL_COMMENTS}" Target="comments.xml"/>
  <Relationship Id="rId3" Type="http://schemas.microsoft.com/office/2011/relationships/commentsExtended" Target="commentsExtended.xml"/>
</Relationships>"#
    );
    let settings = format!(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:settings xmlns:w="{W_NS}"><w:trackRevisions/></w:settings>"#
    );
    let document = format!(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="{W_NS}" xmlns:r="{R_NS}">
  <w:body>
    <w:p>
      <w:pPr>
        <w:jc w:val="center"/>
        <w:pPrChange w:id="1" w:author="{special_author}" w:date="2026-12-01T09:00:00Z">
          <w:pPr><w:jc w:val="left"/></w:pPr>
        </w:pPrChange>
      </w:pPr>
      <w:commentRangeStart w:id="0"/>
      <w:r>
        <w:rPr>
          <w:b/>
          <w:rPrChange w:id="2" w:author="{special_author}" w:date="2026-12-01T09:01:00Z">
            <w:rPr/>
          </w:rPrChange>
        </w:rPr>
        <w:t xml:space="preserve">Keep </w:t>
      </w:r>
      <w:ins w:id="3" w:author="{special_author}" w:date="2026-12-01T09:02:00Z">
        <w:r><w:t xml:space="preserve">NEW &amp; FRESH </w:t></w:r>
        <w:del w:id="5" w:author="Bob" w:date="2026-12-01T09:04:00Z">
          <w:r><w:delText xml:space="preserve">NESTED_DEL </w:delText></w:r>
        </w:del>
      </w:ins>
      <w:del w:id="4" w:author="Bob" w:date="2026-12-01T09:03:00Z">
        <w:r><w:delText xml:space="preserve">OLD &lt;GONE&gt; </w:delText></w:r>
        <w:ins w:id="6" w:author="{special_author}" w:date="2026-12-01T09:05:00Z">
          <w:r><w:t xml:space="preserve">NESTED_INS </w:t></w:r>
        </w:ins>
      </w:del>
      <w:r><w:t xml:space="preserve">end</w:t></w:r>
    </w:p>
    <w:p>
      <w:commentRangeStart w:id="1"/>
      <w:r><w:t xml:space="preserve">Second paragraph </w:t></w:r>
      <w:commentRangeEnd w:id="0"/>
      <w:r><w:commentReference w:id="0"/></w:r>
      <w:commentRangeEnd w:id="1"/>
      <w:r><w:commentReference w:id="1"/></w:r>
    </w:p>
    <w:sectPr><w:pgSz w:w="12240" w:h="15840"/></w:sectPr>
  </w:body>
</w:document>"#
    );
    let comments = format!(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:comments xmlns:w="{W_NS}" xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml">
  <w:comment w:id="0" w:author="{special_author}" w:date="2026-12-01T10:00:00Z" w:initials="AC">
    <w:p w14:paraId="11111111"><w:r><w:t>{special_comment}</w:t></w:r></w:p>
  </w:comment>
  <w:comment w:id="1" w:author="Bob" w:date="2026-12-01T10:05:00Z" w:initials="BB">
    <w:p w14:paraId="22222222"><w:r><w:t>Spanning review note</w:t></w:r></w:p>
  </w:comment>
  <w:comment w:id="2" w:author="{special_author}" w:date="2026-12-01T10:10:00Z" w:initials="AC">
    <w:p w14:paraId="33333333"><w:r><w:t>Reply confirmed</w:t></w:r></w:p>
  </w:comment>
</w:comments>"#
    );
    let comments_ex = format!(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w15:commentsEx xmlns:w15="{W15_NS}">
  <w15:commentEx w15:paraId="11111111" w15:done="1"/>
  <w15:commentEx w15:paraId="22222222" w15:done="0"/>
  <w15:commentEx w15:paraId="33333333" w15:paraIdParent="11111111" w15:done="0"/>
</w15:commentsEx>"#
    );

    zip_entries(&[
        ("[Content_Types].xml", content_types.as_bytes()),
        ("_rels/.rels", root_rels.as_bytes()),
        ("word/_rels/document.xml.rels", doc_rels.as_bytes()),
        ("word/settings.xml", settings.as_bytes()),
        ("word/document.xml", document.as_bytes()),
        ("word/comments.xml", comments.as_bytes()),
        ("word/commentsExtended.xml", comments_ex.as_bytes()),
    ])
}

/// Self-test run by `assuit --docx-revisions-selftest` (no window opened).
pub fn run_docx_revisions_selftest() -> Result<SelftestReport, String> {
    let fixture = build_fixture_docx()?;
    validate_docx_bytes(&fixture)?;

    // 1. Round-trip open -> save -> reopen preserves tracked changes, property changes, and comments.
    let doc = wordcraft_engine::io::open_bytes("revisions.docx", &fixture)?;
    let saved = wordcraft_engine::io::save_bytes("revisions.docx", &doc)?;
    validate_docx_bytes(&saved)?;
    let audit = audit_docx_package(&saved)?;

    if !audit.track_revisions {
        return Err("trackRevisions flag was lost on round-trip".into());
    }
    if audit.ins_count == 0 || !audit.inserted_text.iter().any(|t| t.contains("NEW & FRESH")) {
        return Err(format!("w:ins text lost: {:?}", audit.inserted_text));
    }
    if audit.del_count == 0 || !audit.deleted_text.iter().any(|t| t.contains("OLD <GONE>")) {
        return Err(format!("w:delText lost: {:?}", audit.deleted_text));
    }
    if !audit.deleted_text.iter().any(|t| t.contains("NESTED_DEL")) {
        return Err(format!("nested w:del inside w:ins lost: {:?}", audit.deleted_text));
    }
    // Note: OOXML's WordCraft model represents a run carrying both `ins` and `del` as deleted
    // (`w:ins > w:del > w:r > w:delText`), so verify NESTED_INS is preserved in either slot
    // and never silently dropped on round-trip.
    if !audit.inserted_text.iter().any(|t| t.contains("NESTED_INS"))
        && !audit.deleted_text.iter().any(|t| t.contains("NESTED_INS"))
    {
        return Err(format!(
            "nested w:ins inside w:del lost: ins={:?} del={:?}",
            audit.inserted_text, audit.deleted_text
        ));
    }
    if audit.rpr_change_count == 0 || audit.ppr_change_count == 0 {
        return Err(format!(
            "property changes lost: rPrChange={} pPrChange={}",
            audit.rpr_change_count, audit.ppr_change_count
        ));
    }
    if !audit.comments_part_wired || audit.comments.len() < 3 {
        return Err(format!(
            "comments lost or unwired: wired={} count={}",
            audit.comments_part_wired,
            audit.comments.len()
        ));
    }
    if audit.range_starts < 2 || audit.range_ends < 2 || audit.references < 2 {
        return Err(format!(
            "comment range markers lost: start={} end={} ref={}",
            audit.range_starts, audit.range_ends, audit.references
        ));
    }
    let xml_escaped = audit
        .comments
        .iter()
        .any(|c| c.text.contains("Check & verify <tag> \"quote\" 'apos'"));
    if !xml_escaped {
        return Err(format!("XML special chars corrupted: {:?}", audit.comments));
    }
    if !audit.authors.contains("Alice & Co") || !audit.authors.contains("Bob") {
        return Err(format!("revision authors lost: {:?}", audit.authors));
    }

    // 2. Add, edit, and delete a comment through Book's real WordCraft commands.
    let mut book = crate::book::Book::open_bytes("revisions.docx", &saved)?;
    let cid = book.add_comment("Added <safe> & escaped")?;
    book.edit_comment(cid, "Edited <safe> & escaped")?;
    let edited_saved = book.file_bytes("revisions.docx")?;
    let edited_audit = audit_docx_package(&edited_saved)?;
    if !edited_audit.comments_part_wired
        || !edited_audit.comments.iter().any(|c| c.text == "Edited <safe> & escaped")
    {
        return Err("added/edited comment did not round-trip".into());
    }
    book.delete_comment(cid)?;
    let deleted_saved = book.file_bytes("revisions.docx")?;
    let deleted_audit = audit_docx_package(&deleted_saved)?;
    if deleted_audit.comments.iter().any(|c| c.text == "Edited <safe> & escaped") {
        return Err("deleted comment still present after save".into());
    }

    // 3. Accept All keeps inserted text and removes deleted text.
    let mut accept_book = crate::book::Book::open_bytes("revisions.docx", &saved)?;
    accept_book.accept_all_changes()?;
    let accepted_bytes = accept_book.file_bytes("accepted.docx")?;
    let accepted_audit = audit_docx_package(&accepted_bytes)?;
    let accepted_text = accept_book.text();
    let accepted_ok = accepted_audit.ins_count == 0
        && accepted_audit.del_count == 0
        && accepted_audit.rpr_change_count == 0
        && accepted_audit.ppr_change_count == 0
        && accepted_text.contains("NEW & FRESH")
        && !accepted_text.contains("OLD <GONE>");
    if !accepted_ok {
        return Err(format!("accept all failed: text={accepted_text:?} audit={accepted_audit:?}"));
    }

    // 4. Reject All drops inserted text and restores deleted text.
    let mut reject_book = crate::book::Book::open_bytes("revisions.docx", &saved)?;
    reject_book.reject_all_changes()?;
    let rejected_bytes = reject_book.file_bytes("rejected.docx")?;
    let rejected_audit = audit_docx_package(&rejected_bytes)?;
    let rejected_text = reject_book.text();
    let rejected_ok = rejected_audit.ins_count == 0
        && rejected_audit.del_count == 0
        && rejected_audit.rpr_change_count == 0
        && rejected_audit.ppr_change_count == 0
        && !rejected_text.contains("NEW & FRESH")
        && rejected_text.contains("OLD <GONE>");
    if !rejected_ok {
        return Err(format!("reject all failed: text={rejected_text:?} audit={rejected_audit:?}"));
    }

    // 5. DoS guard rejects billion-laughs DTD declaration in word/comments.xml.
    let lol_xml = br#"<?xml version="1.0"?>
<!DOCTYPE comments [
  <!ENTITY lol "lol">
  <!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">
]>
<w:comments xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:comment w:id="0"><w:p><w:r><w:t>&lol2;</w:t></w:r></w:p></w:comment></w:comments>"#;
    let lol_docx = zip_entries(&[
        ("word/document.xml", br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p/></w:body></w:document>"#),
        ("word/comments.xml", lol_xml),
    ])?;
    let dos_rejected = validate_docx_bytes(&lol_docx).is_err()
        && validate_comment_text("bad\u{0001}ctrl").is_err();
    if !dos_rejected {
        return Err("DoS/DTD or control-char guard did not reject malicious input".into());
    }

    Ok(SelftestReport {
        ins: audit.ins_count,
        del: audit.del_count,
        prop_changes: audit.rpr_change_count + audit.ppr_change_count,
        comments: audit.comments.len(),
        xml_escaped,
        accepted_ok,
        rejected_ok,
        dos_rejected,
        bytes: saved.len(),
    })
}
