// SPDX-License-Identifier: GPL-3.0-only
//! OPML subscription lists: every `outline` with an `xmlUrl`, at any depth (folders
//! are flattened), and an OPML 2.0 file written back from a list.
use crate::store::Subscription;
use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use sex_xml::{decode, parse, Node};

const ONES: u64 = 0x0101_0101_0101_0101;
const LOW7: u64 = 0x7f7f_7f7f_7f7f_7f7f;
const SLOT_EMPTY: u32 = 0;

/// Borrow-free SWAR byte-equality mask: bit 7 of each matching lane is set, zero false positives.
#[inline(always)]
fn eq_mask_u64(word: u64, splat: u64) -> u64 {
    let x = word ^ splat;
    !(((x & LOW7).wrapping_add(LOW7)) | x | LOW7)
}

#[inline]
fn find_byte_swar(bytes: &[u8], start: usize, needle: u8) -> Option<usize> {
    let splat = (needle as u64) * ONES;
    let mut i = start;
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
        if bytes[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn fx_hash(bs: &[u8]) -> u64 {
    let mut h: u64 = 0;
    let mut i = 0;
    while i + 8 <= bs.len() {
        let w = u64::from_le_bytes([
            bs[i], bs[i + 1], bs[i + 2], bs[i + 3],
            bs[i + 4], bs[i + 5], bs[i + 6], bs[i + 7],
        ]);
        h = (h.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
        i += 8;
    }
    while i < bs.len() {
        h = (h.rotate_left(5) ^ bs[i] as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
        i += 1;
    }
    h
}

#[inline]
fn dedup_contains(slots: &[u32], subs: &[Subscription], url: &str, h: u64) -> bool {
    let mask = slots.len() - 1;
    let mut p = (h as usize) & mask;
    loop {
        let v = slots[p];
        if v == SLOT_EMPTY {
            return false;
        }
        if subs[(v - 1) as usize].url == url {
            return true;
        }
        p = (p + 1) & mask;
    }
}

#[inline]
fn dedup_insert(slots: &mut [u32], idx: usize, h: u64) {
    let mask = slots.len() - 1;
    let mut p = (h as usize) & mask;
    while slots[p] != SLOT_EMPTY {
        p = (p + 1) & mask;
    }
    slots[p] = (idx + 1) as u32;
}

fn push_unique(
    subs: &mut Vec<Subscription>,
    slots: &mut Vec<u32>,
    url: &str,
    title: &str,
) {
    let h = fx_hash(url.as_bytes());
    if dedup_contains(slots, subs, url, h) {
        return;
    }
    if (subs.len() + 1) * 10 > slots.len() * 7 {
        let cap = (slots.len() * 2).max(16);
        *slots = vec![SLOT_EMPTY; cap];
        for (i, s) in subs.iter().enumerate() {
            dedup_insert(slots, i, fx_hash(s.url.as_bytes()));
        }
    }
    let idx = subs.len();
    subs.push(Subscription { url: String::from(url), title: String::from(title) });
    dedup_insert(slots, idx, h);
}

#[inline]
fn local_bytes(name: &[u8]) -> &[u8] {
    match name.iter().rposition(|&b| b == b':') {
        Some(p) => &name[p + 1..],
        None => name,
    }
}

#[inline]
fn is_xml_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

/// Fast streaming `<outline ...>` extractor; returns `None` on comments, CDATA,
/// DOCTYPE, namespaced attributes, or malformed markup so `sex_xml::parse` handles them.
fn import_fast(text: &str) -> Option<Vec<Subscription>> {
    let bytes = text.as_bytes();
    let est = (bytes.len() / 96 + 1).max(8);
    let mut subs: Vec<Subscription> = Vec::new();
    let mut slots = vec![SLOT_EMPTY; (est * 2).max(16).next_power_of_two()];
    let mut i = 0usize;

    while let Some(lt) = find_byte_swar(bytes, i, b'<') {
        let after = lt + 1;
        if after >= bytes.len() {
            return None;
        }
        let b0 = bytes[after];
        if b0 == b'!' {
            return None; // Comments, CDATA, DOCTYPE -> full parser.
        }
        if b0 == b'?' {
            let close = find_byte_swar(bytes, after + 1, b'>')?;
            if close == after + 1 || bytes[close - 1] != b'?' {
                return None;
            }
            i = close + 1;
            continue;
        }
        if b0 == b'/' {
            let close = find_byte_swar(bytes, after + 1, b'>')?;
            i = close + 1;
            continue;
        }
        let mut p = after;
        while p < bytes.len() && !is_xml_ws(bytes[p]) && bytes[p] != b'>' && bytes[p] != b'/' {
            p += 1;
        }
        let tag = local_bytes(&bytes[after..p]);
        let is_outline = tag.eq_ignore_ascii_case(b"outline");
        if !is_outline {
            // Skip non-outline start tag, respecting quoted attribute values containing '>'.
            while p < bytes.len() {
                let c = bytes[p];
                if c == b'>' {
                    p += 1;
                    break;
                }
                if c == b'"' || c == b'\'' {
                    let close_q = find_byte_swar(bytes, p + 1, c)?;
                    p = close_q + 1;
                } else {
                    p += 1;
                }
            }
            i = p;
            continue;
        }

        let mut xml_url: Option<&str> = None;
        let mut title: Option<&str> = None;
        let mut text_attr: Option<&str> = None;
        loop {
            while p < bytes.len() && is_xml_ws(bytes[p]) {
                p += 1;
            }
            if p >= bytes.len() {
                return None;
            }
            if bytes[p] == b'>' {
                p += 1;
                break;
            }
            if bytes[p] == b'/' {
                if bytes.get(p + 1) != Some(&b'>') {
                    return None;
                }
                p += 2;
                break;
            }
            let ks = p;
            while p < bytes.len() && !is_xml_ws(bytes[p]) && bytes[p] != b'=' && bytes[p] != b'>' && bytes[p] != b'/' {
                p += 1;
            }
            let key = &bytes[ks..p];
            if key.is_empty() || key.contains(&b':') {
                return None; // Namespaced or malformed attribute -> full parser.
            }
            while p < bytes.len() && is_xml_ws(bytes[p]) {
                p += 1;
            }
            if bytes.get(p) != Some(&b'=') {
                return None;
            }
            p += 1;
            while p < bytes.len() && is_xml_ws(bytes[p]) {
                p += 1;
            }
            let quote = *bytes.get(p)?;
            if quote != b'"' && quote != b'\'' {
                return None;
            }
            let vs = p + 1;
            let ve = find_byte_swar(bytes, vs, quote)?;
            let val = &text[vs..ve];
            if xml_url.is_none() && key.eq_ignore_ascii_case(b"xmlUrl") {
                xml_url = Some(val);
            } else if title.is_none() && key.eq_ignore_ascii_case(b"title") {
                title = Some(val);
            } else if text_attr.is_none() && key.eq_ignore_ascii_case(b"text") {
                text_attr = Some(val);
            }
            p = ve + 1;
        }
        i = p;

        if let Some(raw_url) = xml_url {
            let decoded_url: Cow<'_, str> = if raw_url.as_bytes().contains(&b'&') {
                Cow::Owned(decode(raw_url))
            } else {
                Cow::Borrowed(raw_url)
            };
            let url = decoded_url.trim();
            if url.is_empty() {
                continue;
            }
            let raw_title = title.or(text_attr).unwrap_or("");
            let decoded_title: Cow<'_, str> = if raw_title.as_bytes().contains(&b'&') {
                Cow::Owned(decode(raw_title))
            } else {
                Cow::Borrowed(raw_title)
            };
            push_unique(&mut subs, &mut slots, url, decoded_title.trim());
        }
    }
    Some(subs)
}

pub fn import(text: &str) -> Vec<Subscription> {
    if let Some(subs) = import_fast(text) {
        return subs;
    }
    let doc = parse(text);
    let mut tmp: Vec<&Node> = doc.elements().collect();
    let mut stack: Vec<&Node> = tmp.drain(..).rev().collect();
    let mut subs: Vec<Subscription> = Vec::new();
    let mut slots = vec![SLOT_EMPTY; 16];
    while let Some(e) = stack.pop() {
        if e.is("outline") {
            if let Some(url) = e.attr("xmlUrl").map(str::trim).filter(|u| !u.is_empty()) {
                let title = e.attr("title").or(e.attr("text")).unwrap_or("").trim();
                push_unique(&mut subs, &mut slots, url, title);
            }
        }
        tmp.extend(e.elements());
        stack.extend(tmp.drain(..).rev());
    }
    subs
}

/// Appends XML-escaped text matching `sex_xml::escape` (`&`, `<`, `>`, `"`), zero alloc.
#[inline]
fn write_escaped(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let amp = (b'&' as u64) * ONES;
    let lt = (b'<' as u64) * ONES;
    let gt = (b'>' as u64) * ONES;
    let quot = (b'"' as u64) * ONES;
    let mut run = 0usize;
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        let mut m = eq_mask_u64(w, amp)
            | eq_mask_u64(w, lt)
            | eq_mask_u64(w, gt)
            | eq_mask_u64(w, quot);
        while m != 0 {
            let pos = i + (m.trailing_zeros() as usize >> 3);
            if pos > run {
                out.push_str(&s[run..pos]);
            }
            let rep = match bytes[pos] {
                b'&' => "&amp;",
                b'<' => "&lt;",
                b'>' => "&gt;",
                _ => "&quot;",
            };
            out.push_str(rep);
            run = pos + 1;
            m &= m - 1;
        }
        i += 8;
    }
    while i < bytes.len() {
        let b = bytes[i];
        let rep = match b {
            b'&' => "&amp;",
            b'<' => "&lt;",
            b'>' => "&gt;",
            b'"' => "&quot;",
            _ => {
                i += 1;
                continue;
            }
        };
        if i > run {
            out.push_str(&s[run..i]);
        }
        out.push_str(rep);
        run = i + 1;
        i += 1;
    }
    if run < bytes.len() {
        out.push_str(&s[run..]);
    }
}

pub fn export(subs: &[Subscription]) -> String {
    const HEAD: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<opml version=\"2.0\">\n  <head><title>Gossip subscriptions</title></head>\n  <body>\n";
    const FOOT: &str = "  </body>\n</opml>\n";
    let mut cap = HEAD.len() + FOOT.len();
    for f in subs {
        let t = if f.title.is_empty() { &f.url } else { &f.title };
        cap += 72 + t.len() * 2 + f.url.len();
    }
    let mut s = String::with_capacity(cap);
    s.push_str(HEAD);
    let mut esc_title = String::with_capacity(128);
    for f in subs {
        let raw_title = if f.title.is_empty() { &f.url } else { &f.title };
        esc_title.clear();
        write_escaped(&mut esc_title, raw_title);
        s.push_str("    <outline type=\"rss\" text=\"");
        s.push_str(&esc_title);
        s.push_str("\" title=\"");
        s.push_str(&esc_title);
        s.push_str("\" xmlUrl=\"");
        write_escaped(&mut s, &f.url);
        s.push_str("\"/>\n");
    }
    s.push_str(FOOT);
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_and_fallback_import_match_and_handle_edge_cases() {
        let cases = [
            "<?xml version=\"1.0\"?><opml version=\"2.0\"><body><outline text='Single' xmlUrl='http://a/1?x=1&amp;y=2'/><outline text=\"Dup\" xmlUrl=\"http://a/1?x=1&amp;y=2\"/></body></opml>",
            "<?xml version=\"1.0\"?><opml><body><!-- comment --><outline title=\"T &lt;1&gt;\" text=\"X\" xmlUrl=\"http://a/2\"/><outline text=\"Bad\" xmlUrl=\"\"/></body></opml>",
            "<opml><body><o:outline text=\"NS\" xmlUrl=\"http://a/3\"/><outline ns:title=\"Q\" text=\"Fallback\" xmlUrl=\"http://a/4\"/><outline text=\"A\" title=\"First\" title=\"Second\" xmlUrl=\"http://a/5\"/></body></opml>",
            "<opml><body><outline text=\"gt > inside attr\" xmlUrl=\"http://a/6\"/><outline text=\"nested\"><outline text=\"leaf\" xmlUrl=\"http://a/7\"/></outline></body></opml>",
        ];
        for xml in cases {
            let doc = parse(xml);
            let mut tmp: Vec<&Node> = doc.elements().collect();
            let mut stack: Vec<&Node> = tmp.drain(..).rev().collect();
            let mut expected: Vec<Subscription> = Vec::new();
            while let Some(e) = stack.pop() {
                if e.is("outline") {
                    if let Some(url) = e.attr("xmlUrl").map(str::trim).filter(|u| !u.is_empty()) {
                        if !expected.iter().any(|s| s.url == url) {
                            let title = e.attr("title").or(e.attr("text")).unwrap_or("").trim();
                            expected.push(Subscription { url: String::from(url), title: String::from(title) });
                        }
                    }
                }
                tmp.extend(e.elements());
                stack.extend(tmp.drain(..).rev());
            }
            assert_eq!(import(xml), expected, "xml={xml}");
        }
        // Export escaping matches sex_xml::escape verbatim (including leaving apostrophe unescaped).
        let subs = alloc::vec![Subscription {
            url: String::from("https://ex.org/?a=1&b=2"),
            title: String::from("A & B <C> \"D\" 'E' café"),
        }];
        let out = export(&subs);
        assert!(out.contains("title=\"A &amp; B &lt;C&gt; &quot;D&quot; 'E' café\""));
        assert_eq!(import(&out), subs);
    }
}
