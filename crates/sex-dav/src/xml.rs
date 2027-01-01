// SPDX-License-Identifier: GPL-3.0-only
//! A small XML reader for WebDAV replies: elements with resolved namespaces, their
//! attributes and text. It reads what servers send (declarations, comments,
//! processing instructions, CDATA, the five named entities and character
//! references) and refuses what it cannot read rather than guessing. A DOCTYPE is
//! refused, so no entity can expand. Depth and size are bounded by the caller's body
//! limit and [`MAX_DEPTH`].
use alloc::string::String;
use alloc::vec::Vec;

pub const MAX_DEPTH: usize = 64;
pub const MAX_NODES: usize = 262_144;
pub const MAX_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_NS_LEN: usize = 2048;

const ONES: u64 = 0x0101_0101_0101_0101;
const LOW7: u64 = 0x7f7f_7f7f_7f7f_7f7f;
const HIGHS: u64 = 0x8080_8080_8080_8080;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error { Syntax, Unbalanced, Doctype, TooDeep, TooLarge }

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Node { Element(Element), Text(String) }

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Element {
    /// The namespace URI ("" when none) and the local name.
    pub ns: String,
    pub name: String,
    pub attrs: Vec<(String, String)>,
    pub children: Vec<Node>,
}

impl Element {
    pub fn is(&self, ns: &str, name: &str) -> bool { self.ns == ns && self.name == name }
    pub fn elements(&self) -> impl Iterator<Item = &Element> {
        self.children.iter().filter_map(|n| match n { Node::Element(e) => Some(e), _ => None })
    }
    /// The first child element named so.
    pub fn child(&self, ns: &str, name: &str) -> Option<&Element> { self.elements().find(|e| e.is(ns, name)) }
    pub fn children_named<'a>(&'a self, ns: &'a str, name: &'a str) -> impl Iterator<Item = &'a Element> + 'a {
        self.elements().filter(move |e| e.is(ns, name))
    }
    /// The first element named so at any depth below this one.
    pub fn find(&self, ns: &str, name: &str) -> Option<&Element> {
        for e in self.elements() {
            if e.is(ns, name) { return Some(e); }
            if let Some(f) = e.find(ns, name) { return Some(f); }
        }
        None
    }
    /// All the text inside, children's included.
    pub fn text(&self) -> String {
        let mut out = String::new();
        fn walk(e: &Element, out: &mut String) {
            for n in &e.children { match n { Node::Text(t) => out.push_str(t), Node::Element(c) => walk(c, out) } }
        }
        walk(self, &mut out);
        out
    }
}

/// Borrow-free SWAR byte-equality mask: bit 7 of each matching lane is set, zero false positives.
#[inline(always)]
fn eq_mask_u64(word: u64, splat: u64) -> u64 {
    let x = word ^ splat;
    !(((x & LOW7).wrapping_add(LOW7)) | x | LOW7)
}

#[inline]
fn find_byte(bytes: &[u8], needle: u8) -> Option<usize> {
    let splat = (needle as u64) * ONES;
    let mut i = 0;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        let m = eq_mask_u64(w, splat);
        if m != 0 {
            return Some(i + (m.trailing_zeros() as usize >> 3));
        }
        i += 8;
    }
    while i < bytes.len() {
        if bytes[i] == needle { return Some(i); }
        i += 1;
    }
    None
}

#[inline]
fn find_tag_delim(bytes: &[u8], mut i: usize) -> Option<usize> {
    const DQ: u64 = (b'"' as u64) * ONES;
    const SQ: u64 = (b'\'' as u64) * ONES;
    const GT: u64 = (b'>' as u64) * ONES;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        let m = eq_mask_u64(w, DQ) | eq_mask_u64(w, SQ) | eq_mask_u64(w, GT);
        if m != 0 {
            return Some(i + (m.trailing_zeros() as usize >> 3));
        }
        i += 8;
    }
    while i < bytes.len() {
        if matches!(bytes[i], b'"' | b'\'' | b'>') { return Some(i); }
        i += 1;
    }
    None
}

#[inline]
fn find_xml_special(bytes: &[u8], mut i: usize) -> Option<usize> {
    const AMP: u64 = (b'&' as u64) * ONES;
    const LT: u64 = (b'<' as u64) * ONES;
    const GT: u64 = (b'>' as u64) * ONES;
    const DQ: u64 = (b'"' as u64) * ONES;
    const SQ: u64 = (b'\'' as u64) * ONES;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        let lt_20 = !(((w & LOW7).wrapping_add(0x6060_6060_6060_6060)) | w | LOW7);
        let mut m = eq_mask_u64(w, AMP)
            | eq_mask_u64(w, LT)
            | eq_mask_u64(w, GT)
            | eq_mask_u64(w, DQ)
            | eq_mask_u64(w, SQ)
            | (w & HIGHS)
            | lt_20;
        while m != 0 {
            let off = m.trailing_zeros() as usize >> 3;
            let b = bytes[i + off];
            if !matches!(b, b'\t' | b'\n' | b'\r') {
                return Some(i + off);
            }
            m &= m - 1;
        }
        i += 8;
    }
    while i < bytes.len() {
        let b = bytes[i];
        if matches!(b, b'&' | b'<' | b'>' | b'"' | b'\'')
            || b >= 0x80
            || (b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r'))
        {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn is_xml_char(c: char) -> bool {
    matches!(c as u32, 0x9 | 0xA | 0xD | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF)
}

/// Text with `&`, `<`, `>`, `"` and `'` escaped, for element text and attribute values.
/// Characters disallowed in XML 1.0 (such as NUL and other ASCII control characters) are stripped.
pub fn escape(text: &str) -> String {
    let bytes = text.as_bytes();
    let Some(first) = find_xml_special(bytes, 0) else {
        return String::from(text);
    };
    let mut out = String::with_capacity(text.len() + 32);
    out.push_str(&text[..first]);
    let mut i = first;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b'&' => { out.push_str("&amp;"); i += 1; }
            b'<' => { out.push_str("&lt;"); i += 1; }
            b'>' => { out.push_str("&gt;"); i += 1; }
            b'"' => { out.push_str("&quot;"); i += 1; }
            b'\'' => { out.push_str("&apos;"); i += 1; }
            b'\t' | b'\n' | b'\r' | 0x20..=0x7f => { out.push(b as char); i += 1; }
            b if b < 0x20 => { i += 1; }
            _ => {
                let Some(c) = text[i..].chars().next() else { break };
                if is_xml_char(c) { out.push(c); }
                i += c.len_utf8();
            }
        }
    }
    out
}

#[inline]
fn decode_into(raw: &str, first_amp: usize, out: &mut String) -> Result<(), Error> {
    let bytes = raw.as_bytes();
    let mut start = 0;
    let mut i = first_amp;
    loop {
        out.push_str(&raw[start..i]);
        let semi_rel = find_byte(&bytes[i..], b';').ok_or(Error::Syntax)?;
        let end = i + semi_rel;
        let name = &raw[i + 1..end];
        match name {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            n if n.starts_with("#x") || n.starts_with("#X") => {
                let hex = &n[2..];
                if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) { return Err(Error::Syntax); }
                let ch = u32::from_str_radix(hex, 16).ok().and_then(char::from_u32).filter(|&c| is_xml_char(c)).ok_or(Error::Syntax)?;
                out.push(ch);
            }
            n if n.starts_with('#') => {
                let dec = &n[1..];
                if dec.is_empty() || !dec.bytes().all(|b| b.is_ascii_digit()) { return Err(Error::Syntax); }
                let ch = dec.parse::<u32>().ok().and_then(char::from_u32).filter(|&c| is_xml_char(c)).ok_or(Error::Syntax)?;
                out.push(ch);
            }
            _ => return Err(Error::Syntax),
        }
        start = end + 1;
        match find_byte(&bytes[start..], b'&') {
            Some(off) => i = start + off,
            None => {
                out.push_str(&raw[start..]);
                return Ok(());
            }
        }
    }
}

#[inline]
fn decode_owned(raw: &str) -> Result<String, Error> {
    let Some(first) = find_byte(raw.as_bytes(), b'&') else {
        return Ok(String::from(raw));
    };
    let mut out = String::with_capacity(raw.len());
    decode_into(raw, first, &mut out)?;
    Ok(out)
}

#[inline]
fn decode_borrow<'a>(raw: &'a str, scratch: &'a mut String) -> Result<&'a str, Error> {
    let Some(first) = find_byte(raw.as_bytes(), b'&') else {
        return Ok(raw);
    };
    scratch.clear();
    scratch.reserve(raw.len());
    decode_into(raw, first, scratch)?;
    Ok(scratch.as_str())
}

#[inline]
fn trim_start_fast(s: &str) -> &str {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && b[i] <= b' ' && matches!(b[i], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
        i += 1;
    }
    if i < b.len() && b[i] >= 0x80 {
        s[i..].trim_start()
    } else {
        &s[i..]
    }
}

/// An element as read, before its prefixes are resolved.
struct Open<'a> {
    prefixed: &'a str,
    attrs: Vec<(String, String)>,
    scope: Vec<(&'a str, String)>,
    children: Vec<Node>,
}

#[inline]
fn resolve(scopes: &[Open<'_>], extra: &[(&str, String)], prefix: &str, total_scopes: usize) -> Option<String> {
    if total_scopes > 0 || !extra.is_empty() {
        for (p, uri) in extra.iter().rev() {
            if *p == prefix { return Some(uri.clone()); }
        }
        for o in scopes.iter().rev() {
            for (p, uri) in o.scope.iter().rev() {
                if *p == prefix { return Some(uri.clone()); }
            }
        }
    }
    match prefix {
        "" => Some(String::new()),
        "xml" => Some(String::from("http://www.w3.org/XML/1998/namespace")),
        _ => None,
    }
}

#[inline(always)]
fn split(name: &str) -> (&str, &str) { name.split_once(':').unwrap_or(("", name)) }

#[inline(always)]
fn charge(nodes: &mut usize, used: &mut usize, budget: usize, add_nodes: usize, add_bytes: usize) -> Result<(), Error> {
    *nodes = nodes.saturating_add(add_nodes);
    *used = used.saturating_add(add_bytes);
    if *nodes > MAX_NODES || *used > budget { return Err(Error::TooLarge); }
    Ok(())
}

/// Reads a document and returns its root element.
pub fn parse(text: &str) -> Result<Element, Error> {
    if text.len() > MAX_BYTES { return Err(Error::TooLarge); }
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let byte_budget = text.len().saturating_mul(16).max(1 << 20).min(MAX_BYTES);
    let mut nodes: usize = 0;
    let mut used_bytes: usize = 0;
    let mut stack: Vec<Open<'_>> = Vec::new();
    let mut total_scopes: usize = 0;
    let mut root: Option<Element> = None;
    let mut scratch = String::new();
    let mut i = 0;
    let b = text.as_bytes();
    while i < b.len() {
        if b[i] != b'<' {
            let end = find_byte(&b[i..], b'<').map_or(b.len(), |j| i + j);
            let raw = &text[i..end];
            match stack.last_mut() {
                Some(o) => {
                    let t = decode_owned(raw)?;
                    if !t.is_empty() {
                        charge(&mut nodes, &mut used_bytes, byte_budget, 1, t.len())?;
                        o.children.push(Node::Text(t));
                    }
                }
                None => {
                    let t = decode_borrow(raw, &mut scratch)?;
                    if !t.trim().is_empty() { return Err(Error::Syntax); }
                }
            }
            i = end;
            continue;
        }
        let rest = &text[i..];
        let rb = &b[i..];
        if rb.starts_with(b"<?") {
            let end = rest[2..].find("?>").ok_or(Error::Syntax)?;
            i += end + 4;
        } else if rb.starts_with(b"<!--") {
            let end = rest[4..].find("-->").ok_or(Error::Syntax)?;
            i += end + 7;
        } else if rb.starts_with(b"<![CDATA[") {
            let end = rest.find("]]>").ok_or(Error::Syntax)?;
            let cdata = String::from(&rest[9..end]);
            charge(&mut nodes, &mut used_bytes, byte_budget, 1, cdata.len())?;
            stack.last_mut().ok_or(Error::Syntax)?.children.push(Node::Text(cdata));
            i += end + 3;
        } else if rb.starts_with(b"<!") {
            return Err(Error::Doctype);
        } else if rb.starts_with(b"</") {
            let end = find_byte(rb, b'>').ok_or(Error::Syntax)?;
            let name = rest[2..end].trim();
            let open = stack.pop().ok_or(Error::Unbalanced)?;
            total_scopes -= open.scope.len();
            if open.prefixed != name { return Err(Error::Unbalanced); }
            let e = close(&stack, open, total_scopes, &mut nodes, &mut used_bytes, byte_budget)?;
            match stack.last_mut() {
                Some(p) => p.children.push(Node::Element(e)),
                None => { if root.is_some() { return Err(Error::Syntax); } root = Some(e); }
            }
            i += end + 1;
        } else {
            // A start tag: name, attributes, then `>` or `/>`, quotes respected.
            let mut j = 1;
            let mut quote = 0u8;
            let tag_end = loop {
                let Some(pos) = (if quote == 0 {
                    find_tag_delim(rb, j)
                } else {
                    find_byte(&rb[j..], quote).map(|rel| j + rel)
                }) else {
                    return Err(Error::Syntax);
                };
                let c = rb[pos];
                if quote != 0 {
                    quote = 0;
                    j = pos + 1;
                } else if c == b'"' || c == b'\'' {
                    quote = c;
                    j = pos + 1;
                } else {
                    break pos;
                }
            };
            let inner = &rest[1..tag_end];
            let (inner, empty) = match inner.strip_suffix('/') { Some(s) => (s, true), None => (inner, false) };
            let name_end = inner.as_bytes().iter().position(u8::is_ascii_whitespace).unwrap_or(inner.len());
            let prefixed = &inner[..name_end];
            if prefixed.is_empty() { return Err(Error::Syntax); }
            let mut attrs = Vec::new();
            let mut scope = Vec::new();
            let mut a = trim_start_fast(&inner[name_end..]);
            while !a.is_empty() {
                let eq = find_byte(a.as_bytes(), b'=').ok_or(Error::Syntax)?;
                let key = a[..eq].trim();
                if key.is_empty() { return Err(Error::Syntax); }
                let v = trim_start_fast(&a[eq + 1..]);
                let q = *v.as_bytes().first().ok_or(Error::Syntax)?;
                if q != b'"' && q != b'\'' { return Err(Error::Syntax); }
                let close_at = find_byte(&v.as_bytes()[1..], q).ok_or(Error::Syntax)? + 1;
                let value = decode_owned(&v[1..close_at])?;
                if key == "xmlns" {
                    if value.len() > MAX_NS_LEN { return Err(Error::TooLarge); }
                    scope.push(("", value));
                } else if let Some(p) = key.strip_prefix("xmlns:") {
                    if value.len() > MAX_NS_LEN { return Err(Error::TooLarge); }
                    scope.push((p, value));
                } else {
                    attrs.push((String::from(split(key).1), value));
                }
                a = trim_start_fast(&v[close_at + 1..]);
            }
            if stack.len() >= MAX_DEPTH { return Err(Error::TooDeep); }
            let added = scope.len();
            let open = Open { prefixed, attrs, scope, children: Vec::new() };
            if empty {
                let e = close(&stack, open, total_scopes, &mut nodes, &mut used_bytes, byte_budget)?;
                match stack.last_mut() {
                    Some(p) => p.children.push(Node::Element(e)),
                    None => { if root.is_some() { return Err(Error::Syntax); } root = Some(e); }
                }
            } else {
                total_scopes += added;
                stack.push(open);
            }
            i += tag_end + 1;
        }
    }
    if !stack.is_empty() { return Err(Error::Unbalanced); }
    root.ok_or(Error::Syntax)
}

#[inline]
fn close(stack: &[Open<'_>], open: Open<'_>, total_scopes: usize, nodes: &mut usize, used: &mut usize, budget: usize) -> Result<Element, Error> {
    let (prefix, name) = split(open.prefixed);
    let ns = resolve(stack, &open.scope, prefix, total_scopes).ok_or(Error::Syntax)?;
    let attr_bytes: usize = open.attrs.iter().map(|(k, v)| k.len() + v.len()).sum();
    charge(nodes, used, budget, 1, ns.len() + name.len() + attr_bytes)?;
    Ok(Element { ns, name: String::from(name), attrs: open.attrs, children: open.children })
}

#[cfg(test)]
mod boundary_tests {
    /// Server replies are untrusted: no prefix of odd, multibyte markup may panic
    /// (the bug fuzzing found in sex-xml, issue #261).
    #[test]
    fn multibyte_and_stray_quotes_never_panic() {
        let bytes: &[u8] = &[38, 60, 75, 10, 61, 34, 34, 255];
        let _ = super::parse(&alloc::string::String::from_utf8_lossy(bytes));
        let messy = "<d:a =\"\"\"é ='x'ü \"ä\" b=ö xmlns:d=\"DAV:\"/>текст<d:p 日本=\"語\" \"\"\"€>x</d:p><![CDATA[ü]]><!--é-->&#xé;&é;";
        for (n, _) in messy.char_indices() { let _ = super::parse(&messy[..n]); }
        let _ = super::parse(messy);
    }

    #[test]
    fn escape_and_parse_edge_cases() {
        assert_eq!(super::escape("plain\tline\n\rok"), "plain\tline\n\rok");
        assert_eq!(super::escape("a&b<c>d\"e'f\x00\x08\u{fffe}é"), "a&amp;b&lt;c&gt;d&quot;e&apos;fé");
        let doc = "  \n<?xml version=\"1.0\"?><d:r xmlns:d=\"DAV:\" d:k=\"v&amp;1\"><d:t><![CDATA[a<b>c]]></d:t></d:r>\n";
        let root = super::parse(doc).unwrap();
        assert!(root.is("DAV:", "r"));
        assert_eq!(root.attrs, alloc::vec![(alloc::string::String::from("k"), alloc::string::String::from("v&1"))]);
        assert_eq!(root.child("DAV:", "t").unwrap().text(), "a<b>c");
        assert!(super::parse("text outside<r/>").is_err());
    }
}
