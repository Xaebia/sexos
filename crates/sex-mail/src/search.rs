// SPDX-License-Identifier: GPL-3.0-only
//! Searching the offline store, the way Mail.app and KMail's quick search do: words
//! match the sender, recipients, subject and text, all of them must match, and a few
//! keys narrow it: `from:`, `to:`, `subject:`, `is:unread`, `is:flagged`,
//! `has:attachment`, `"exact phrase"`, and `-word` to leave out.
use alloc::collections::BinaryHeap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cmp::Reverse;

use crate::store::{flag, Mailstore, Summary};

const LO: u64 = 0x0101_0101_0101_0101;
const LOW7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
const HI: u64 = 0x8080_8080_8080_8080;

const FOLD_LUT: [u8; 256] = {
    let mut lut = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        lut[i] = if i >= b'A' as usize && i <= b'Z' as usize { (i + 32) as u8 } else { i as u8 };
        i += 1;
    }
    lut
};

/// Carry-free SWAR zero-byte detector: sets bit 7 of lane `k` iff byte `k` is 0.
#[inline(always)]
fn zero_bytes(x: u64) -> u64 {
    !(((x & LOW7) + LOW7) | x) & HI
}

#[inline(always)]
fn swar_ci_params(b: u8) -> (u64, u64) {
    if b.is_ascii_alphabetic() {
        (0x20u64 * LO, ((b | 0x20) as u64) * LO)
    } else {
        (0, (b as u64) * LO)
    }
}

/// Exact case-insensitive substring check for an ASCII haystack and pre-folded needle.
/// Uses carry-free 8-byte SWAR first/last-byte filtering with zero heap allocation.
#[inline]
fn contains_ascii_ci(hay: &[u8], needle: &[u8]) -> bool {
    let n = needle.len();
    if n == 0 { return true; }
    if n > hay.len() { return false; }
    let limit = hay.len() - n + 1;
    let first = needle[0];
    let (mf, tf) = swar_ci_params(first);
    if n == 1 {
        let mut i = 0;
        while i + 8 <= limit {
            let w = u64::from_le_bytes(hay[i..i + 8].try_into().unwrap());
            if zero_bytes((w | mf) ^ tf) != 0 { return true; }
            i += 8;
        }
        return hay[i..limit].iter().any(|&b| FOLD_LUT[b as usize] == first);
    }
    let last_off = n - 1;
    let last = needle[last_off];
    let (ml, tl) = swar_ci_params(last);
    let mid = &needle[1..last_off];
    let mut i = 0;
    while i + 8 <= limit {
        let wf = u64::from_le_bytes(hay[i..i + 8].try_into().unwrap());
        let wl = u64::from_le_bytes(hay[i + last_off..i + last_off + 8].try_into().unwrap());
        let mut hits = zero_bytes((wf | mf) ^ tf) & zero_bytes((wl | ml) ^ tl);
        while hits != 0 {
            let off = (hits.trailing_zeros() >> 3) as usize;
            let pos = i + off;
            if hay[pos + 1..pos + last_off]
                .iter()
                .zip(mid)
                .all(|(&x, &y)| FOLD_LUT[x as usize] == y)
            {
                return true;
            }
            hits &= hits - 1;
        }
        i += 8;
    }
    while i < limit {
        if FOLD_LUT[hay[i] as usize] == first
            && FOLD_LUT[hay[i + last_off] as usize] == last
            && hay[i + 1..i + last_off]
                .iter()
                .zip(mid)
                .all(|(&x, &y)| FOLD_LUT[x as usize] == y)
        {
            return true;
        }
        i += 1;
    }
    false
}

/// Exact byte-slice substring check using carry-free 8-byte SWAR first/last filtering.
#[inline]
fn contains_bytes(hay: &[u8], needle: &[u8]) -> bool {
    let n = needle.len();
    if n == 0 { return true; }
    if n > hay.len() { return false; }
    let limit = hay.len() - n + 1;
    let first = needle[0];
    let tf = (first as u64) * LO;
    if n == 1 {
        let mut i = 0;
        while i + 8 <= limit {
            let w = u64::from_le_bytes(hay[i..i + 8].try_into().unwrap());
            if zero_bytes(w ^ tf) != 0 { return true; }
            i += 8;
        }
        return hay[i..limit].contains(&first);
    }
    let last_off = n - 1;
    let last = needle[last_off];
    let tl = (last as u64) * LO;
    let mid = &needle[1..last_off];
    let mut i = 0;
    while i + 8 <= limit {
        let wf = u64::from_le_bytes(hay[i..i + 8].try_into().unwrap());
        let wl = u64::from_le_bytes(hay[i + last_off..i + last_off + 8].try_into().unwrap());
        let mut hits = zero_bytes(wf ^ tf) & zero_bytes(wl ^ tl);
        while hits != 0 {
            let off = (hits.trailing_zeros() >> 3) as usize;
            let pos = i + off;
            if &hay[pos + 1..pos + last_off] == mid { return true; }
            hits &= hits - 1;
        }
        i += 8;
    }
    while i < limit {
        if hay[i] == first && hay[i + last_off] == last && &hay[i + 1..i + last_off] == mid {
            return true;
        }
        i += 1;
    }
    false
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Term { Any(String), Not(String), From(String), To(String), Subject(String), Unread, Flagged, Attachment }

/// A parsed query.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Query { terms: Vec<Term> }

fn fold_into(s: &str, out: &mut String) {
    if s.is_ascii() {
        out.reserve(s.len());
        for b in s.bytes() {
            out.push(FOLD_LUT[b as usize] as char);
        }
        return;
    }
    for c in s.chars().flat_map(char::to_lowercase) {
        out.push(match c {
            'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => 'a',
            'è' | 'é' | 'ê' | 'ë' => 'e',
            'ì' | 'í' | 'î' | 'ï' => 'i',
            'ò' | 'ó' | 'ô' | 'õ' | 'ö' => 'o',
            'ù' | 'ú' | 'û' | 'ü' => 'u',
            'ç' => 'c',
            'ñ' => 'n',
            c => c,
        });
    }
}

fn fold(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    fold_into(s, &mut out);
    out
}

#[inline]
fn field_contains(field: &str, needle: &str, buf: &mut String) -> bool {
    if field.is_ascii() {
        if !needle.is_ascii() { return false; }
        contains_ascii_ci(field.as_bytes(), needle.as_bytes())
    } else {
        buf.clear();
        fold_into(field, buf);
        contains_bytes(buf.as_bytes(), needle.as_bytes())
    }
}

#[inline]
fn any_field_contains(m: &Summary, needle: &str, buf: &mut String) -> bool {
    if !needle.as_bytes().contains(&b'\n') {
        return field_contains(&m.from, needle, buf)
            || field_contains(&m.to, needle, buf)
            || field_contains(&m.cc, needle, buf)
            || field_contains(&m.subject, needle, buf)
            || field_contains(&m.snippet, needle, buf);
    }
    buf.clear();
    for (i, part) in [m.from.as_str(), &m.to, &m.cc, &m.subject, &m.snippet].into_iter().enumerate() {
        if i > 0 { buf.push('\n'); }
        fold_into(part, buf);
    }
    contains_bytes(buf.as_bytes(), needle.as_bytes())
}

impl Query {
    pub fn parse(q: &str) -> Query {
        let mut terms = Vec::new();
        let mut cur = String::new();
        let mut quoted = false;
        let push_word = |w: &mut String, terms: &mut Vec<Term>| {
            if w.is_empty() { return; }
            let lw = fold(w);
            w.clear();
            let t = if let Some(v) = lw.strip_prefix("from:") { Term::From(v.into()) }
                else if let Some(v) = lw.strip_prefix("to:") { Term::To(v.into()) }
                else if let Some(v) = lw.strip_prefix("subject:") { Term::Subject(v.into()) }
                else if lw == "is:unread" { Term::Unread }
                else if lw == "is:flagged" || lw == "is:starred" { Term::Flagged }
                else if lw == "has:attachment" || lw == "has:attachments" { Term::Attachment }
                else if let Some(v) = lw.strip_prefix('-').filter(|v| !v.is_empty()) { Term::Not(v.into()) }
                else { Term::Any(lw) };
            if !matches!(&t, Term::Any(v) | Term::From(v) | Term::To(v) | Term::Subject(v) if v.is_empty()) { terms.push(t); }
        };
        for c in q.chars() {
            match c {
                '"' => { quoted = !quoted; if !quoted { push_word(&mut cur, &mut terms); } }
                c if c.is_whitespace() && !quoted => push_word(&mut cur, &mut terms),
                c => cur.push(c),
            }
        }
        push_word(&mut cur, &mut terms);
        Query { terms }
    }
    pub fn is_empty(&self) -> bool { self.terms.is_empty() }

    fn matches_with_buf(&self, m: &Summary, buf: &mut String) -> bool {
        // 1. Cheap integer flag checks first.
        for t in &self.terms {
            match t {
                Term::Unread if m.flags & flag::SEEN != 0 => return false,
                Term::Flagged if m.flags & flag::FLAGGED == 0 => return false,
                Term::Attachment if m.attachments == 0 => return false,
                _ => {}
            }
        }
        // 2. Targeted header fields before full snippet/joined scan.
        for t in &self.terms {
            match t {
                Term::From(w) if !field_contains(&m.from, w, buf) => return false,
                Term::To(w) if !field_contains(&m.to, w, buf) && !field_contains(&m.cc, w, buf) => return false,
                Term::Subject(w) if !field_contains(&m.subject, w, buf) => return false,
                _ => {}
            }
        }
        // 3. Full-message terms with zero join allocations unless needle contains `\n`.
        for t in &self.terms {
            match t {
                Term::Any(w) if !any_field_contains(m, w, buf) => return false,
                Term::Not(w) if any_field_contains(m, w, buf) => return false,
                _ => {}
            }
        }
        true
    }

    pub fn matches(&self, m: &Summary) -> bool {
        let mut buf = String::new();
        self.matches_with_buf(m, &mut buf)
    }
}

/// A search hit: (account, folder, uid).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hit { pub account: String, pub folder: String, pub uid: u32, pub date: i64 }

/// Every match in the store (or in one account), newest first, at most `max`.
/// Maintains a bounded top-`max` min-heap without cloning `account`/`folder` for non-winners.
pub fn search(s: &Mailstore, account: Option<&str>, q: &Query, max: usize) -> Vec<Hit> {
    if max == 0 { return Vec::new(); }
    // Key orders worst winner at heap root: smallest date, smallest uid, largest seq.
    let mut top: BinaryHeap<(Reverse<i64>, Reverse<u32>, usize, usize, usize)> = BinaryHeap::new();
    let mut buf = String::new();
    let mut seq = 0usize;
    for (fi, f) in s.folders.iter().enumerate() {
        if !account.is_none_or(|a| a == f.account) { continue; }
        for (mi, m) in f.mail.iter().enumerate() {
            if m.flags & flag::DELETED != 0 { continue; }
            let cur_seq = seq;
            seq += 1;
            // Fast skip: if heap is full and this message cannot beat the current worst top-K hit,
            // don't even evaluate text search terms!
            if top.len() == max {
                if let Some(&(Reverse(wd), Reverse(wu), _, _, _)) = top.peek() {
                    if (m.date, m.uid) < (wd, wu) { continue; }
                }
            }
            if !q.matches_with_buf(m, &mut buf) { continue; }
            let entry = (Reverse(m.date), Reverse(m.uid), cur_seq, fi, mi);
            if top.len() < max {
                top.push(entry);
            } else if let Some(mut root) = top.peek_mut() {
                if (m.date, m.uid, Reverse(cur_seq)) > (root.0 .0, root.1 .0, Reverse(root.2)) {
                    *root = entry;
                }
            }
        }
    }
    let mut winners = top.into_vec();
    winners.sort_unstable_by(|a, b| b.0 .0.cmp(&a.0 .0).then(b.1 .0.cmp(&a.1 .0)).then(a.2.cmp(&b.2)));
    winners
        .into_iter()
        .map(|(Reverse(date), Reverse(uid), _, fi, _)| Hit {
            account: s.folders[fi].account.clone(),
            folder: s.folders[fi].name.to_string(),
            uid,
            date,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Folder;
    #[test]
    fn queries() {
        let m = |uid, from: &str, subject: &str, flags, att| Summary { uid, from: from.into(), subject: subject.into(), flags, attachments: att, date: uid as i64, ..Summary::default() };
        let mut s = Mailstore::default();
        s.folders.push(Folder { account: "a".into(), name: "INBOX".into(), mail: alloc::vec![
            m(1, "Renée <r@x>", "Café ce soir", flag::SEEN, 0),
            m(2, "Bob <b@y>", "Invoice March", 0, 1),
            m(3, "Bob <b@y>", "Dinner \"at seven\"", flag::FLAGGED, 0),
        ], ..Folder::default() });
        let uids = |q: &str| search(&s, None, &Query::parse(q), 10).iter().map(|h| h.uid).collect::<Vec<_>>();
        assert_eq!(uids("cafe"), [1]);
        assert_eq!(uids("from:bob"), [3, 2]);
        assert_eq!(uids("from:bob -invoice"), [3]);
        assert_eq!(uids("is:unread"), [3, 2]);
        assert_eq!(uids("has:attachment bob"), [2]);
        assert_eq!(uids("\"at seven\""), [3]);
        assert_eq!(uids("is:flagged subject:dinner"), [3]);
        assert!(Query::parse("  ").is_empty());
    }

    #[test]
    fn cross_field_newline_unicode_and_topk_stability() {
        let mut s = Mailstore::default();
        s.folders.push(Folder { account: "a".into(), name: "F1".into(), mail: alloc::vec![
            Summary { uid: 1, from: "A".into(), to: "B".into(), subject: "Alpha".into(), date: 10, ..Summary::default() },
            Summary { uid: 2, from: "C".into(), to: "D".into(), subject: "Beta".into(), date: 20, ..Summary::default() },
            Summary { uid: 3, from: "E".into(), to: "F".into(), subject: "Kelvin".into(), date: 20, ..Summary::default() },
        ], ..Folder::default() });
        s.folders.push(Folder { account: "a".into(), name: "F2".into(), mail: alloc::vec![
            Summary { uid: 2, from: "C".into(), to: "D".into(), subject: "Gamma".into(), date: 20, ..Summary::default() },
        ], ..Folder::default() });
        // Cross-field newline phrase still matches exactly like join("\n").
        assert_eq!(search(&s, None, &Query::parse("\"a\nb\""), 10).iter().map(|h| h.uid).collect::<Vec<_>>(), [1]);
        // Non-ASCII Kelvin sign lowercases to ASCII 'k' via fold_into (never bypassed by ASCII fast path).
        assert_eq!(search(&s, None, &Query::parse("kelvin"), 10).iter().map(|h| h.uid).collect::<Vec<_>>(), [3]);
        // Top-K == 0 and stable tie-breaking for equal (date, uid) across folders.
        assert!(search(&s, None, &Query::parse(""), 0).is_empty());
        let top2 = search(&s, None, &Query::parse(""), 2);
        assert_eq!(top2.iter().map(|h| (h.uid, h.folder.as_str())).collect::<Vec<_>>(), [(3, "F1"), (2, "F1")]);
    }

    #[test]
    fn swar_ci_handles_single_and_adjacent_bytes_without_borrow() {
        assert!(contains_ascii_ci(b"\x00\x01AbCd\x7f\xfeZ", b"abcd"));
        assert!(contains_ascii_ci(b"x\x00\x01Y", b"y"));
        assert!(!contains_ascii_ci(b"\x00\x01\x00\x01\x00\x01\x00\x01", b"a"));
        assert!(contains_ascii_ci(b"hello world", b"lo wo"));
        assert!(!contains_ascii_ci(b"hello world", b"lo wz"));
        assert!(!contains_ascii_ci(b"short", b"much longer"));
    }
}
