// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The XML eSCL needs: elements, text and the five predefined entities. Namespace
//! prefixes are dropped (`scan:ColorMode` is `ColorMode`), attributes are skipped,
//! and declarations, comments and CDATA are handled. Small and strict enough for
//! scanner capability documents; not a general XML library.
use alloc::string::{String, ToString};
use alloc::vec::Vec;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Element {
    /// Local name, without the namespace prefix.
    pub name: String,
    pub text: String,
    pub children: Vec<Element>,
}

impl Element {
    pub fn child(&self, name: &str) -> Option<&Element> { self.children.iter().find(|c| c.name == name) }
    pub fn children_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a Element> + 'a {
        self.children.iter().filter(move |c| c.name == name)
    }
    /// The element at a path of child names.
    pub fn path(&self, names: &[&str]) -> Option<&Element> {
        names.iter().try_fold(self, |e, n| e.child(n))
    }
    /// Every descendant (depth first) with this name.
    pub fn find_all<'a>(&'a self, name: &str, out: &mut Vec<&'a Element>) {
        for c in &self.children {
            if c.name == name { out.push(c); }
            c.find_all(name, out);
        }
    }
    pub fn text_of(&self, name: &str) -> Option<&str> { self.child(name).map(|c| c.text.trim()) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Error;

pub const MAX_DOC_BYTES: usize = 1024 * 1024;
pub const MAX_DEPTH: usize = 64;
pub const MAX_ELEMENTS: usize = 4096;
pub const MAX_TAG_BYTES: usize = 16 * 1024;

fn is_valid_name_part(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else { return false };
    let ok_start = |c: char| c.is_alphabetic() || c == '_' || c == '-';
    let ok_cont = |c: char| c.is_alphanumeric() || matches!(c, '_' | '-' | '.');
    ok_start(first) && chars.all(ok_cont)
}

fn parse_qname(name: &str) -> Option<&str> {
    if name.is_empty() {
        return None;
    }
    match name.split_once(':') {
        Some((prefix, local)) => {
            if is_valid_name_part(prefix) && is_valid_name_part(local) {
                Some(local)
            } else {
                None
            }
        }
        None => is_valid_name_part(name).then_some(name),
    }
}

fn is_valid_xml_char(c: char) -> bool {
    let u = c as u32;
    matches!(u, 0x09 | 0x0A | 0x0D | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF)
}

fn unescape(s: &str, out: &mut String) -> Result<(), Error> {
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let after = &rest[i..];
        let Some(end) = after.find(';') else {
            out.push_str(after);
            return Ok(());
        };
        let ent = &after[1..end];
        match ent {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            _ => {
                if let Some(hex) = ent.strip_prefix("#x") {
                    if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                        return Err(Error);
                    }
                    let c = u32::from_str_radix(hex, 16)
                        .ok()
                        .and_then(char::from_u32)
                        .filter(|&c| is_valid_xml_char(c))
                        .ok_or(Error)?;
                    out.push(c);
                } else if let Some(dec) = ent.strip_prefix('#') {
                    if dec.is_empty() || !dec.bytes().all(|b| b.is_ascii_digit()) {
                        return Err(Error);
                    }
                    let c = dec
                        .parse::<u32>()
                        .ok()
                        .and_then(char::from_u32)
                        .filter(|&c| is_valid_xml_char(c))
                        .ok_or(Error)?;
                    out.push(c);
                } else {
                    // Never expand custom/DTD entities (prevents Billion Laughs).
                    out.push_str(&after[..=end]);
                }
            }
        }
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    Ok(())
}

/// The document's root element.
///
/// Enforces bounded document size, nesting depth, element count, and tag size,
/// and rejects DTD / `<!DOCTYPE` / `<!ENTITY` declarations to prevent entity
/// expansion (Billion Laughs) and stack overflow DoS.
pub fn parse(doc: &str) -> Result<Element, Error> {
    if doc.len() > MAX_DOC_BYTES || doc.bytes().any(|b| b == 0) {
        return Err(Error);
    }
    let mut stack: Vec<Element> = Vec::new();
    let mut root: Option<Element> = None;
    let mut element_count = 0usize;
    let mut rest = doc;
    while !rest.is_empty() {
        let Some(lt) = rest.find('<') else {
            if let Some(top) = stack.last_mut() {
                unescape(rest, &mut top.text)?;
            } else if !rest.trim().is_empty() {
                return Err(Error);
            }
            break;
        };
        if lt > 0 {
            let chunk = &rest[..lt];
            if let Some(top) = stack.last_mut() {
                unescape(chunk, &mut top.text)?;
            } else if !chunk.trim().is_empty() {
                return Err(Error);
            }
        }
        rest = &rest[lt..];
        if let Some(r) = rest.strip_prefix("<!--") {
            let end = r.find("-->").ok_or(Error)?;
            rest = &r[end + 3..];
        } else if let Some(r) = rest.strip_prefix("<![CDATA[") {
            let top = stack.last_mut().ok_or(Error)?;
            let end = r.find("]]>").ok_or(Error)?;
            top.text.push_str(&r[..end]);
            rest = &r[end + 3..];
        } else if let Some(r) = rest.strip_prefix("<?") {
            let rb = r.as_bytes();
            let search_len = rb.len().min(MAX_TAG_BYTES);
            let end = rb[..search_len].windows(2).position(|w| w == b"?>").ok_or(Error)?;
            rest = &r[end + 2..];
        } else if rest.starts_with("<!") {
            // Reject <!DOCTYPE, <!ENTITY, <!ELEMENT, etc.
            return Err(Error);
        } else if let Some(r) = rest.strip_prefix("</") {
            let rb = r.as_bytes();
            let search_len = rb.len().min(MAX_TAG_BYTES);
            let end = rb[..search_len].iter().position(|&b| b == b'>').ok_or(Error)?;
            let close_name = parse_qname(r[..end].trim()).ok_or(Error)?;
            let e = stack.pop().ok_or(Error)?;
            if e.name != close_name { return Err(Error); }
            match stack.last_mut() {
                Some(p) => p.children.push(e),
                None => {
                    if root.is_some() { return Err(Error); }
                    root = Some(e);
                }
            }
            rest = &r[end + 1..];
        } else {
            if stack.is_empty() && root.is_some() {
                return Err(Error);
            }
            // A start tag; attribute values may hold '>' inside quotes.
            let b = rest.as_bytes();
            let limit = b.len().min(MAX_TAG_BYTES);
            let mut i = 1;
            let mut quote = 0u8;
            let mut found = false;
            while i < limit {
                match b[i] {
                    q @ (b'"' | b'\'') if quote == 0 => quote = q,
                    q if q == quote => quote = 0,
                    b'<' if quote == 0 => return Err(Error),
                    b'>' if quote == 0 => { found = true; break; }
                    _ => {}
                }
                i += 1;
            }
            if !found || quote != 0 { return Err(Error); }
            let raw_inner = &rest[1..i];
            let (inner, empty) = match raw_inner.strip_suffix('/') {
                Some(s) => (s, true),
                None => (raw_inner, false),
            };
            let name_end = inner.find(|c: char| c.is_whitespace()).unwrap_or(inner.len());
            let qname = &inner[..name_end];
            let local_name = parse_qname(qname).ok_or(Error)?;
            element_count += 1;
            if element_count > MAX_ELEMENTS {
                return Err(Error);
            }
            let e = Element { name: local_name.to_string(), ..Default::default() };
            if empty {
                match stack.last_mut() {
                    Some(p) => p.children.push(e),
                    None => {
                        if root.is_some() { return Err(Error); }
                        root = Some(e);
                    }
                }
            } else {
                if stack.len() >= MAX_DEPTH {
                    return Err(Error);
                }
                stack.push(e);
            }
            rest = &rest[i + 1..];
        }
    }
    if !stack.is_empty() { return Err(Error); }
    root.ok_or(Error)
}

/// Text escaped for an element body.
pub fn escape(s: &str) -> String {
    let mut o = String::new();
    for c in s.chars() {
        match c { '&' => o.push_str("&amp;"), '<' => o.push_str("&lt;"), '>' => o.push_str("&gt;"), c => o.push(c) }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn small_document() {
        let e = parse("<?xml version=\"1.0\"?><!-- c --><a:Root xmlns:a=\"x>y\"><a:B>1 &amp; 2</a:B><C/><![CDATA[<z>]]></a:Root>").unwrap();
        assert_eq!(e.name, "Root");
        assert_eq!(e.text_of("B"), Some("1 & 2"));
        assert!(e.child("C").is_some());
        assert_eq!(e.text, "<z>");
        assert!(parse("<a><b></a>").is_err());
    }
}
