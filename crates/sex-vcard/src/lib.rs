// SPDX-License-Identifier: GPL-3.0-only
//! Contacts for Crush: vCard 3.0 (RFC 2426) and 4.0 (RFC 6350) read and written, an
//! address book that searches, sorts and keeps each card's CardDAV state, all tested
//! on the host.
//!
//! Reading unfolds lines, resolves escapes, takes `TYPE=` in both versions' forms
//! (`TYPE=work,voice`, `TYPE=WORK;TYPE=CELL`, bare v2.1 `WORK`), ignores group
//! prefixes (`item1.EMAIL`), decodes v2.1 QUOTED-PRINTABLE, and keeps any property it
//! does not know verbatim so writing the card back loses nothing.
#![no_std]

extern crate alloc;

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

#[inline]
fn contains_ascii_icase(hay: &str, needle_lower: &str) -> bool {
    let hb = hay.as_bytes();
    let nb = needle_lower.as_bytes();
    if nb.is_empty() { return true; }
    if nb.len() > hb.len() { return false; }
    let n0 = nb[0];
    let n0_up = n0.to_ascii_uppercase();
    let limit = hb.len() - nb.len();
    let mut i = 0;
    while i <= limit {
        let b = hb[i];
        if b == n0 || b == n0_up {
            let mut matched = true;
            let mut j = 1;
            while j < nb.len() {
                if hb[i + j].to_ascii_lowercase() != nb[j] {
                    matched = false;
                    break;
                }
                j += 1;
            }
            if matched { return true; }
        }
        i += 1;
    }
    false
}

#[inline]
fn contains_digits(hay: &str, needle_digits: &[u8]) -> bool {
    let mut stack = [0u8; 64];
    let mut n = 0usize;
    let mut overflow: Option<Vec<u8>> = None;
    for &b in hay.as_bytes() {
        if !b.is_ascii_digit() { continue; }
        if let Some(ref mut v) = overflow {
            v.push(b);
        } else if n < stack.len() {
            stack[n] = b;
            n += 1;
        } else {
            let mut v = Vec::with_capacity(128);
            v.extend_from_slice(&stack[..n]);
            v.push(b);
            overflow = Some(v);
        }
    }
    let digits = overflow.as_deref().unwrap_or(&stack[..n]);
    if needle_digits.len() > digits.len() { return false; }
    digits.windows(needle_digits.len()).any(|w| w == needle_digits)
}

#[inline]
fn fnv1a_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

#[inline]
fn hash_uid(uid: &str) -> u64 {
    fnv1a_bytes(0xcbf2_9ce4_8422_2325, uid.as_bytes())
}

#[inline]
fn hash_disp_email(disp: &str, email: Option<&Typed>) -> u64 {
    let h = fnv1a_bytes(0xcbf2_9ce4_8422_2325, disp.as_bytes());
    let h = h.wrapping_mul(0x100_0000_01b3) ^ 0xFF;
    match email {
        None => h,
        Some(e) => {
            let mut h = h.wrapping_mul(0x100_0000_01b3) ^ 1;
            for k in &e.kinds {
                h = fnv1a_bytes(h, k.as_bytes());
                h = h.wrapping_mul(0x100_0000_01b3) ^ 0xFE;
            }
            fnv1a_bytes(h, e.value.as_bytes())
        }
    }
}

/// Compact open-addressed index into `contacts` (`u32::MAX` marks empty slots).
struct IdxTable {
    slots: Vec<u32>,
    len: usize,
}

impl IdxTable {
    fn with_capacity(cap: usize) -> Self {
        let size = (cap.saturating_mul(2)).max(16).next_power_of_two();
        Self { slots: alloc::vec![u32::MAX; size], len: 0 }
    }

    fn is_empty(&self) -> bool { self.len == 0 }

    fn grow<H: Fn(usize) -> u64>(&mut self, hash_of: H) {
        let new_len = self.slots.len() * 2;
        let old = core::mem::replace(&mut self.slots, alloc::vec![u32::MAX; new_len]);
        let mask = self.slots.len() - 1;
        for idx in old {
            if idx == u32::MAX { continue; }
            let mut pos = hash_of(idx as usize) as usize & mask;
            while self.slots[pos] != u32::MAX { pos = (pos + 1) & mask; }
            self.slots[pos] = idx;
        }
    }

    fn find<P: Fn(usize) -> bool>(&self, hash: u64, pred: P) -> bool {
        if self.len == 0 { return false; }
        let mask = self.slots.len() - 1;
        let mut pos = hash as usize & mask;
        loop {
            let idx = self.slots[pos];
            if idx == u32::MAX { return false; }
            if pred(idx as usize) { return true; }
            pos = (pos + 1) & mask;
        }
    }

    fn insert<H: Fn(usize) -> u64>(&mut self, idx: usize, hash: u64, hash_of: H) {
        if (self.len + 1) * 2 > self.slots.len() {
            self.grow(hash_of);
        }
        let mask = self.slots.len() - 1;
        let mut pos = hash as usize & mask;
        while self.slots[pos] != u32::MAX { pos = (pos + 1) & mask; }
        self.slots[pos] = idx as u32;
        self.len += 1;
    }
}

#[inline]
fn display_cow(c: &Contact) -> Cow<'_, str> {
    if !c.name.trim().is_empty() { return Cow::Borrowed(&c.name); }
    let mut parts = [&c.n[3], &c.n[1], &c.n[2], &c.n[0], &c.n[4]].into_iter().filter(|s| !s.is_empty());
    if let Some(first) = parts.next() {
        let mut s = String::from(first.as_str());
        for p in parts { s.push(' '); s.push_str(p); }
        return Cow::Owned(s);
    }
    if !c.org.is_empty() { return Cow::Borrowed(&c.org); }
    match c.emails.first() {
        Some(e) => Cow::Borrowed(&e.value),
        None => Cow::Borrowed("(no name)"),
    }
}

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

struct Folder<'a> {
    out: &'a mut String,
    width: usize,
}

impl<'a> Folder<'a> {
    #[inline]
    fn new(out: &'a mut String) -> Self { Self { out, width: 0 } }

    #[inline]
    fn push_str(&mut self, s: &str) {
        let b = s.as_bytes();
        if s.is_ascii() {
            let mut off = 0;
            while off < b.len() {
                let room = 75usize.saturating_sub(self.width);
                if room == 0 {
                    self.out.push_str("\r\n ");
                    self.width = 1;
                    continue;
                }
                let take = room.min(b.len() - off);
                self.out.push_str(&s[off..off + take]);
                self.width += take;
                off += take;
            }
            return;
        }
        for ch in s.chars() {
            let clen = ch.len_utf8();
            if self.width + clen > 75 { self.out.push_str("\r\n "); self.width = 1; }
            self.out.push(ch);
            self.width += clen;
        }
    }

    #[inline]
    fn push_escaped(&mut self, value: &str) {
        let b = value.as_bytes();
        let mut start = 0;
        let mut i = 0;
        while i < b.len() {
            let rep = match b[i] {
                b'\\' => "\\\\",
                b';' => "\\;",
                b',' => "\\,",
                b'\n' => "\\n",
                b'\r' => "",
                _ => { i += 1; continue; }
            };
            if i > start { self.push_str(&value[start..i]); }
            if !rep.is_empty() { self.push_str(rep); }
            i += 1;
            start = i;
        }
        if start < b.len() { self.push_str(&value[start..]); }
    }

    #[inline]
    fn push_type_param(&mut self, kinds: &[String], version: u8) {
        let mut wrote = false;
        for k in kinds {
            if k.is_empty() { continue; }
            if !wrote {
                self.push_str(";TYPE=");
                wrote = true;
            } else {
                self.push_str(",");
            }
            if version >= 4 || k.bytes().all(|b| !b.is_ascii_lowercase()) {
                self.push_str(k);
            } else {
                for b in k.bytes() {
                    let ch = b.to_ascii_uppercase() as char;
                    if self.width + 1 > 75 { self.out.push_str("\r\n "); self.width = 1; }
                    self.out.push(ch);
                    self.width += 1;
                }
            }
        }
    }

    #[inline]
    fn push_display(&mut self, c: &Contact) {
        match display_cow(c) {
            Cow::Borrowed(s) => self.push_escaped(s),
            Cow::Owned(s) => self.push_escaped(&s),
        }
    }

    #[inline]
    fn finish(self) { self.out.push_str("\r\n"); }
}

/// A value with its kinds (`work`, `home`, `cell`...), lower case.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Typed { pub kinds: Vec<String>, pub value: String }

impl Typed {
    pub fn new(kind: &str, value: &str) -> Typed { Typed { kinds: if kind.is_empty() { Vec::new() } else { alloc::vec![kind.into()] }, value: value.into() } }
    pub fn label(&self) -> &str { self.kinds.iter().find(|k| !matches!(k.as_str(), "internet" | "pref" | "voice")).map_or("", |k| k.as_str()) }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Address { pub kinds: Vec<String>, pub po_box: String, pub extended: String, pub street: String, pub city: String, pub region: String, pub code: String, pub country: String }

impl Address {
    /// One line: street, code city, region, country (the empty parts left out).
    pub fn line(&self) -> String {
        let city = [self.code.as_str(), self.city.as_str()].iter().filter(|s| !s.is_empty()).copied().collect::<Vec<_>>().join(" ");
        [self.po_box.as_str(), self.extended.as_str(), self.street.as_str(), city.as_str(), self.region.as_str(), self.country.as_str()]
            .iter().filter(|s| !s.is_empty()).copied().collect::<Vec<_>>().join(", ")
    }
}

/// Where a card stands against its server copy (CardDAV).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SyncState { #[default] Clean, New, Modified, Deleted }

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Contact {
    pub uid: String,
    /// FN: the name as shown.
    pub name: String,
    /// N: family, given, additional, prefixes, suffixes.
    pub n: [String; 5],
    pub nickname: String,
    pub org: String,
    pub title: String,
    pub emails: Vec<Typed>,
    pub phones: Vec<Typed>,
    pub addresses: Vec<Address>,
    pub urls: Vec<String>,
    /// As written: `1990-03-16`, `19900316` or `--0316`.
    pub birthday: String,
    pub note: String,
    pub categories: Vec<String>,
    /// Properties not read, written back as they came (unfolded).
    pub other: Vec<String>,
    /// 3 or 4: the version read, and the one written back.
    pub version: u8,
    pub href: String,
    pub etag: String,
    pub state: SyncState,
}

impl Contact {
    pub fn new(name: &str) -> Contact { Contact { name: name.into(), version: 4, ..Contact::default() } }
    /// The name to show: FN, else N put together, else the organisation or first email.
    pub fn display(&self) -> String {
        if !self.name.trim().is_empty() { return self.name.clone(); }
        let n: Vec<&str> = [&self.n[3], &self.n[1], &self.n[2], &self.n[0], &self.n[4]].iter().map(|s| s.as_str()).filter(|s| !s.is_empty()).collect();
        if !n.is_empty() { return n.join(" "); }
        if !self.org.is_empty() { return self.org.clone(); }
        self.emails.first().map(|e| e.value.clone()).unwrap_or_else(|| String::from("(no name)"))
    }
    /// The key to sort by: family name if known, then the shown name, ignoring case.
    pub fn sort_key(&self) -> String {
        let mut k = if self.n[0].is_empty() { self.display() } else { alloc::format!("{} {}", self.n[0], self.n[1]) };
        k.make_ascii_lowercase();
        k
    }
    /// Whether every word of `query` is in the name, an email, a phone number (digits
    /// compared alone), the organisation, a nickname or a note, ignoring case.
    pub fn matches(&self, query: &str) -> bool {
        let disp = display_cow(self);
        query.split_whitespace().all(|word| {
            let w = word.to_ascii_lowercase();
            let digits = if w.trim_start_matches('+').bytes().all(|b| b.is_ascii_digit()) {
                let d = w.trim_start_matches('+');
                (!d.is_empty()).then_some(d.as_bytes())
            } else {
                None
            };
            self.matches_word(&disp, &w, digits)
        })
    }
    #[inline]
    fn matches_word(&self, disp: &str, w: &str, digits: Option<&[u8]>) -> bool {
        contains_ascii_icase(disp, w)
            || contains_ascii_icase(&self.nickname, w)
            || contains_ascii_icase(&self.org, w)
            || contains_ascii_icase(&self.note, w)
            || self.n.iter().any(|p| contains_ascii_icase(p, w))
            || self.emails.iter().any(|e| contains_ascii_icase(&e.value, w))
            || digits.is_some_and(|d| self.phones.iter().any(|p| contains_digits(&p.value, d)))
            || self.phones.iter().any(|p| contains_ascii_icase(&p.value, w))
    }
    /// Marks a change made here, for the next sync.
    pub fn touch(&mut self) {
        if self.state == SyncState::Clean && !self.href.is_empty() { self.state = SyncState::Modified; }
    }
}

/// Joins folded lines (CRLF or LF, then a space or tab).
pub fn unfold(text: &str) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for raw in text.split('\n') {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        match (line.as_bytes().first(), lines.last_mut()) {
            (Some(b' ' | b'\t'), Some(last)) => last.push_str(&line[1..]),
            _ if line.is_empty() => {}
            _ => lines.push(line.into()),
        }
    }
    lines
}

/// A TEXT value with escapes resolved.
pub fn unescape(value: &str) -> String {
    match unescape_cow(value) {
        Cow::Borrowed(s) => String::from(s),
        Cow::Owned(s) => s,
    }
}

#[inline]
fn unescape_cow(value: &str) -> Cow<'_, str> {
    let b = value.as_bytes();
    let Some(first) = b.iter().position(|&x| x == b'\\') else { return Cow::Borrowed(value); };
    let mut out = String::with_capacity(b.len());
    out.push_str(&value[..first]);
    let mut i = first;
    while i < b.len() {
        let Some(rel) = b[i..].iter().position(|&x| x == b'\\') else {
            out.push_str(&value[i..]);
            break;
        };
        let at = i + rel;
        if at > i { out.push_str(&value[i..at]); }
        if at + 1 < b.len() {
            match b[at + 1] {
                b'n' | b'N' => { out.push('\n'); i = at + 2; }
                _ => {
                    let next = value[at + 1..].chars().next().unwrap();
                    out.push(next);
                    i = at + 1 + next.len_utf8();
                }
            }
        } else {
            break;
        }
    }
    Cow::Owned(out)
}

/// Splits a structured value at unescaped `sep`, each part unescaped.
fn parts(value: &str, sep: u8) -> Vec<String> {
    let b = value.as_bytes();
    let mut out = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'\\' => i += if i + 1 < b.len() { 1 + value[i + 1..].chars().next().unwrap().len_utf8() } else { 1 },
            x if x == sep => {
                out.push(unescape(&value[start..i]));
                i += 1;
                start = i;
            }
            _ => i += 1,
        }
    }
    out.push(unescape(&value[start..]));
    out
}

fn qp_decode(value: &str) -> Cow<'_, str> {
    let b = value.as_bytes();
    let Some(first) = b.iter().position(|&x| x == b'=') else { return Cow::Borrowed(value); };
    let mut out = Vec::with_capacity(b.len());
    out.extend_from_slice(&b[..first]);
    let mut i = first;
    while i < b.len() {
        if b[i] == b'=' && i + 2 < b.len() {
            if let (Some(hi), Some(lo)) = (hex_val(b[i + 1]), hex_val(b[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        let Some(rel) = b[i + 1..].iter().position(|&x| x == b'=') else {
            out.extend_from_slice(&b[i..]);
            break;
        };
        out.extend_from_slice(&b[i..i + 1 + rel]);
        i += 1 + rel;
    }
    Cow::Owned(String::from_utf8_lossy(&out).into_owned())
}

/// One content line: name (group dropped, original case), raw parameters, value.
#[inline]
fn split_line_raw(line: &str) -> Option<(&str, &str, &str)> {
    let b = line.as_bytes();
    let mut quoted = false;
    let mut colon = None;
    for (i, &ch) in b.iter().enumerate() {
        if ch == b'"' { quoted = !quoted; }
        else if ch == b':' && !quoted { colon = Some(i); break; }
    }
    let colon = colon?;
    let head = &line[..colon];
    let (raw_name, params) = match head.split_once(';') {
        Some((n, p)) => (n, p),
        None => (head, ""),
    };
    let raw_name = raw_name.trim();
    let name = raw_name.rsplit('.').next().unwrap_or(raw_name);
    Some((name, params, &line[colon + 1..]))
}

#[inline]
fn has_qp(params: &str) -> bool {
    if params.is_empty() { return false; }
    params.split(';').any(|p| {
        p.split_once('=').is_some_and(|(k, v)| {
            k.trim().eq_ignore_ascii_case("ENCODING")
                && v.trim_matches('"').eq_ignore_ascii_case("QUOTED-PRINTABLE")
        })
    })
}

fn kinds_from_params(params: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if params.is_empty() { return out; }
    for p in params.split(';') {
        let (k, v) = match p.split_once('=') {
            Some((k, v)) => (k.trim(), v.trim_matches('"')),
            // vCard 2.1: a bare parameter is a TYPE.
            None => ("TYPE", p.trim()),
        };
        if k.eq_ignore_ascii_case("PREF") {
            out.push(String::from("pref"));
            continue;
        }
        if !k.eq_ignore_ascii_case("TYPE") { continue; }
        for t in v.split(',') {
            let t = t.trim();
            if t.is_empty() { continue; }
            if !out.iter().any(|x| x.eq_ignore_ascii_case(t)) {
                out.push(t.to_ascii_lowercase());
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error { NotVcard }

/// Iterates unfolded content lines without allocating a `Vec<String>` up front.
fn for_each_unfolded(text: &str, mut f: impl FnMut(&str)) {
    let mut cur: Cow<'_, str> = Cow::Borrowed("");
    let mut has_cur = false;
    for raw in text.split('\n') {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if matches!(line.as_bytes().first(), Some(b' ' | b'\t')) && has_cur {
            cur.to_mut().push_str(&line[1..]);
        } else if line.is_empty() {
            continue;
        } else {
            if has_cur { f(&cur); }
            cur = Cow::Borrowed(line);
            has_cur = true;
        }
    }
    if has_cur { f(&cur); }
}

/// The cards of a `.vcf` file in order. A card left open at the end is skipped.
pub fn parse(text: &str) -> Result<Vec<Contact>, Error> {
    let mut saw_begin = false;
    let mut out = Vec::new();
    let mut cur: Option<Contact> = None;
    for_each_unfolded(text, |line| {
        if !saw_begin && line.trim().eq_ignore_ascii_case("BEGIN:VCARD") {
            saw_begin = true;
        }
        let Some((name, params, raw)) = split_line_raw(line) else { return };
        let value = if has_qp(params) { qp_decode(raw) } else { Cow::Borrowed(raw) };
        let vref = value.as_ref();
        let nb = name.as_bytes();
        let Some(c) = cur.as_mut() else {
            if nb.len() == 5 && name.eq_ignore_ascii_case("BEGIN") && vref.trim().eq_ignore_ascii_case("VCARD") {
                cur = Some(Contact { version: 3, ..Contact::default() });
            }
            return;
        };
        match nb.len() {
            1 => if nb[0].eq_ignore_ascii_case(&b'N') {
                for (i, p) in parts(vref, b';').into_iter().take(5).enumerate() { c.n[i] = p; }
            } else { c.other.push(String::from(line)); },
            2 => if name.eq_ignore_ascii_case("FN") { c.name = unescape(vref); }
                 else { c.other.push(String::from(line)); },
            3 => if name.eq_ignore_ascii_case("END") && vref.trim().eq_ignore_ascii_case("VCARD") {
                out.push(cur.take().unwrap());
            } else if name.eq_ignore_ascii_case("UID") {
                c.uid = String::from(vref.trim().trim_start_matches("urn:uuid:"));
            } else if name.eq_ignore_ascii_case("ORG") {
                let mut org = String::new();
                for p in parts(vref, b';') {
                    if p.is_empty() { continue; }
                    if !org.is_empty() { org.push_str(", "); }
                    org.push_str(&p);
                }
                c.org = org;
            } else if name.eq_ignore_ascii_case("TEL") {
                let u = unescape_cow(vref);
                c.phones.push(Typed { kinds: kinds_from_params(params), value: String::from(u.trim().trim_start_matches("tel:")) });
            } else if name.eq_ignore_ascii_case("ADR") {
                let mut p = parts(vref, b';').into_iter();
                let mut g = || p.next().unwrap_or_default();
                c.addresses.push(Address { kinds: kinds_from_params(params), po_box: g(), extended: g(), street: g(), city: g(), region: g(), code: g(), country: g() });
            } else if name.eq_ignore_ascii_case("URL") {
                c.urls.push(unescape(vref));
            } else if name.eq_ignore_ascii_case("REV") {
            } else { c.other.push(String::from(line)); },
            4 => if name.eq_ignore_ascii_case("NOTE") { c.note = unescape(vref); }
                 else if name.eq_ignore_ascii_case("BDAY") { c.birthday = String::from(vref.trim()); }
                 else { c.other.push(String::from(line)); },
            5 => if name.eq_ignore_ascii_case("EMAIL") {
                let u = unescape_cow(vref);
                c.emails.push(Typed { kinds: kinds_from_params(params), value: String::from(u.trim()) });
            } else if name.eq_ignore_ascii_case("TITLE") { c.title = unescape(vref); }
              else { c.other.push(String::from(line)); },
            6 => if name.eq_ignore_ascii_case("PRODID") {
            } else { c.other.push(String::from(line)); },
            7 => if name.eq_ignore_ascii_case("VERSION") { c.version = if vref.trim().starts_with('4') { 4 } else { 3 }; }
                 else { c.other.push(String::from(line)); },
            8 => if name.eq_ignore_ascii_case("NICKNAME") { c.nickname = unescape(vref); }
                 else { c.other.push(String::from(line)); },
            10 => if name.eq_ignore_ascii_case("CATEGORIES") {
                c.categories = parts(vref, b',').into_iter().filter(|p| !p.is_empty()).collect();
            } else { c.other.push(String::from(line)); },
            _ => c.other.push(String::from(line)),
        }
    });
    if !saw_begin { return Err(Error::NotVcard); }
    Ok(out)
}

/// One card, in the version it was read (or 4 for a new one).
pub fn write(out: &mut String, c: &Contact) {
    let v = if c.version == 3 { 3 } else { 4 };
    out.push_str("BEGIN:VCARD\r\n");
    out.push_str(if v == 3 { "VERSION:3.0\r\n" } else { "VERSION:4.0\r\n" });
    out.push_str("PRODID:-//SexOS//Crush//EN\r\n");
    if !c.uid.is_empty() {
        let mut f = Folder::new(out);
        f.push_str("UID:"); f.push_str(&c.uid); f.finish();
    }
    {
        let mut f = Folder::new(out);
        f.push_str("FN:"); f.push_display(c); f.finish();
    }
    // N is required in 3.0; written whenever any part is known.
    if v == 3 || c.n.iter().any(|p| !p.is_empty()) {
        let mut f = Folder::new(out);
        f.push_str("N:");
        for (i, p) in c.n.iter().enumerate() {
            if i > 0 { f.push_str(";"); }
            f.push_escaped(p);
        }
        f.finish();
    }
    if !c.nickname.is_empty() { let mut f = Folder::new(out); f.push_str("NICKNAME:"); f.push_escaped(&c.nickname); f.finish(); }
    if !c.org.is_empty() { let mut f = Folder::new(out); f.push_str("ORG:"); f.push_escaped(&c.org); f.finish(); }
    if !c.title.is_empty() { let mut f = Folder::new(out); f.push_str("TITLE:"); f.push_escaped(&c.title); f.finish(); }
    for e in &c.emails {
        let mut f = Folder::new(out);
        f.push_str("EMAIL"); f.push_type_param(&e.kinds, v); f.push_str(":"); f.push_str(&e.value); f.finish();
    }
    for p in &c.phones {
        let mut f = Folder::new(out);
        f.push_str("TEL"); f.push_type_param(&p.kinds, v); f.push_str(":"); f.push_str(&p.value); f.finish();
    }
    for a in &c.addresses {
        let mut f = Folder::new(out);
        f.push_str("ADR"); f.push_type_param(&a.kinds, v); f.push_str(":");
        for (i, s) in [&a.po_box, &a.extended, &a.street, &a.city, &a.region, &a.code, &a.country].iter().enumerate() {
            if i > 0 { f.push_str(";"); }
            f.push_escaped(s);
        }
        f.finish();
    }
    for u in &c.urls { let mut f = Folder::new(out); f.push_str("URL:"); f.push_str(u); f.finish(); }
    if !c.birthday.is_empty() { let mut f = Folder::new(out); f.push_str("BDAY:"); f.push_str(&c.birthday); f.finish(); }
    if !c.note.is_empty() { let mut f = Folder::new(out); f.push_str("NOTE:"); f.push_escaped(&c.note); f.finish(); }
    if !c.categories.is_empty() {
        let mut f = Folder::new(out);
        f.push_str("CATEGORIES:");
        for (i, s) in c.categories.iter().enumerate() {
            if i > 0 { f.push_str(","); }
            f.push_escaped(s);
        }
        f.finish();
    }
    for o in &c.other { let mut f = Folder::new(out); f.push_str(o); f.finish(); }
    out.push_str("END:VCARD\r\n");
}

pub fn export<'a>(contacts: impl IntoIterator<Item = &'a Contact>) -> String {
    let mut out = String::new();
    for c in contacts { write(&mut out, c); }
    out
}

/// The address book: the cards, kept in the program's folder as one vCard file with
/// each card's CardDAV state in X-SEXOS- properties (never sent to a server), and the
/// server collection's address and change markers in its first lines.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Book { pub contacts: Vec<Contact>, pub url: String, pub ctag: String, pub sync_token: String }

const META: [&str; 3] = ["X-SEXOS-HREF", "X-SEXOS-ETAG", "X-SEXOS-STATE"];

impl Book {
    pub fn parse(text: &str) -> Book {
        let mut book = Book::default();
        for l in text.lines().take_while(|l| l.starts_with('#')) {
            if let Some((k, v)) = l[1..].trim().split_once('=') {
                match k.trim() { "url" => book.url = v.trim().into(), "ctag" => book.ctag = v.trim().into(), "sync-token" => book.sync_token = v.trim().into(), _ => {} }
            }
        }
        book.contacts = parse(text).unwrap_or_default();
        for c in &mut book.contacts {
            let mut kept = Vec::new();
            for o in core::mem::take(&mut c.other) {
                match o.split_once(':') {
                    Some((k, v)) if k == META[0] => c.href = v.into(),
                    Some((k, v)) if k == META[1] => c.etag = v.into(),
                    Some((k, v)) if k == META[2] => c.state = match v { "new" => SyncState::New, "mod" => SyncState::Modified, "del" => SyncState::Deleted, _ => SyncState::Clean },
                    _ => kept.push(o),
                }
            }
            c.other = kept;
        }
        book
    }
    pub fn serialize(&self) -> String {
        let mut out = String::new();
        let _ = write!(out, "# sex-vcard book 1\n# url={}\n# ctag={}\n# sync-token={}\n", self.url, self.ctag, self.sync_token);
        for c in &self.contacts {
            let mut c2 = c.clone();
            if !c.href.is_empty() { c2.other.push(alloc::format!("{}:{}", META[0], c.href)); }
            if !c.etag.is_empty() { c2.other.push(alloc::format!("{}:{}", META[1], c.etag)); }
            match c.state { SyncState::Clean => {}, SyncState::New => c2.other.push(alloc::format!("{}:new", META[2])), SyncState::Modified => c2.other.push(alloc::format!("{}:mod", META[2])), SyncState::Deleted => c2.other.push(alloc::format!("{}:del", META[2])) }
            write(&mut out, &c2);
        }
        out
    }
    /// Indices of the cards shown for `query` (all for an empty one), sorted by name;
    /// cards waiting to be deleted on the server are left out.
    pub fn search(&self, query: &str) -> Vec<usize> {
        let words: Vec<(String, Option<String>)> = query
            .split_whitespace()
            .map(|word| {
                let w = word.to_ascii_lowercase();
                let d = w.trim_start_matches('+');
                let digits = (!d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())).then(|| String::from(d));
                (w, digits)
            })
            .collect();
        let mut found: Vec<usize> = (0..self.contacts.len())
            .filter(|&i| {
                let c = &self.contacts[i];
                if c.state == SyncState::Deleted { return false; }
                if words.is_empty() { return true; }
                let disp = display_cow(c);
                words.iter().all(|(w, d)| c.matches_word(&disp, w, d.as_deref().map(str::as_bytes)))
            })
            .collect();
        found.sort_by_cached_key(|&i| self.contacts[i].sort_key());
        found
    }
    /// Adds cards not already here (by UID, or without one by name and first email).
    /// Returns how many were new.
    pub fn merge(&mut self, cards: Vec<Contact>) -> usize {
        if cards.is_empty() { return 0; }
        let total = self.contacts.len() + cards.len();
        let mut by_uid = IdxTable::with_capacity(total);
        let mut by_de_no_uid = IdxTable::with_capacity(16);
        for (idx, o) in self.contacts.iter().enumerate() {
            if !o.uid.is_empty() {
                let h = hash_uid(&o.uid);
                let cs = &self.contacts;
                by_uid.insert(idx, h, |j| hash_uid(&cs[j].uid));
            } else {
                let disp = display_cow(o);
                let h = hash_disp_email(&disp, o.emails.first());
                let cs = &self.contacts;
                by_de_no_uid.insert(idx, h, |j| {
                    let d = display_cow(&cs[j]);
                    hash_disp_email(&d, cs[j].emails.first())
                });
            }
        }
        let mut by_de_any: Option<IdxTable> = None;
        let mut added = 0;
        for c in cards {
            let dup = if !c.uid.is_empty() {
                let h_uid = hash_uid(&c.uid);
                let cs = &self.contacts;
                by_uid.find(h_uid, |j| cs[j].uid == c.uid)
                    || (!by_de_no_uid.is_empty() && {
                        let disp = display_cow(&c);
                        let h_de = hash_disp_email(&disp, c.emails.first());
                        by_de_no_uid.find(h_de, |j| {
                            cs[j].uid.is_empty()
                                && display_cow(&cs[j]) == disp
                                && cs[j].emails.first() == c.emails.first()
                        })
                    })
            } else {
                let tbl = by_de_any.get_or_insert_with(|| {
                    let mut t = IdxTable::with_capacity(total);
                    for (idx, o) in self.contacts.iter().enumerate() {
                        let disp = display_cow(o);
                        let h = hash_disp_email(&disp, o.emails.first());
                        let cs = &self.contacts;
                        t.insert(idx, h, |j| {
                            let d = display_cow(&cs[j]);
                            hash_disp_email(&d, cs[j].emails.first())
                        });
                    }
                    t
                });
                let disp = display_cow(&c);
                let h_de = hash_disp_email(&disp, c.emails.first());
                let cs = &self.contacts;
                tbl.find(h_de, |j| {
                    display_cow(&cs[j]) == disp && cs[j].emails.first() == c.emails.first()
                })
            };
            if dup { continue; }
            let idx = self.contacts.len();
            let has_uid = !c.uid.is_empty();
            let h_uid = if has_uid { hash_uid(&c.uid) } else { 0 };
            let h_de = if !has_uid || by_de_any.is_some() {
                let disp = display_cow(&c);
                hash_disp_email(&disp, c.emails.first())
            } else {
                0
            };
            self.contacts.push(c);
            let cs = &self.contacts;
            if has_uid {
                by_uid.insert(idx, h_uid, |j| hash_uid(&cs[j].uid));
            } else {
                by_de_no_uid.insert(idx, h_de, |j| {
                    let d = display_cow(&cs[j]);
                    hash_disp_email(&d, cs[j].emails.first())
                });
            }
            if let Some(ref mut tbl) = by_de_any {
                tbl.insert(idx, h_de, |j| {
                    let d = display_cow(&cs[j]);
                    hash_disp_email(&d, cs[j].emails.first())
                });
            }
            added += 1;
        }
        added
    }
}

#[cfg(test)]
mod perf_edge_tests {
    use super::{export, parse, unescape, Book, Contact, Typed};
    use alloc::vec;

    #[test]
    fn merge_cross_uid_and_empty_uid_matches_linear_spec() {
        let mut a = Contact::new("Same Name");
        a.uid = "u1".into();
        a.emails.push(Typed::new("work", "s@x.org"));
        let mut b = Contact::new("NoUid Name");
        b.emails.push(Typed::new("home", "n@x.org"));
        let mut book = Book { contacts: vec![a, b], ..Book::default() };

        // Empty-uid incoming matches existing non-empty-uid by (display, first email).
        let mut c1 = Contact::new("Same Name");
        c1.emails.push(Typed::new("work", "s@x.org"));
        // Non-empty-uid incoming matches existing empty-uid by (display, first email).
        let mut c2 = Contact::new("NoUid Name");
        c2.uid = "u2".into();
        c2.emails.push(Typed::new("home", "n@x.org"));
        // Different email kind makes first email distinct.
        let mut c3 = Contact::new("Same Name");
        c3.emails.push(Typed::new("home", "s@x.org"));
        assert_eq!(book.merge(vec![c1, c2, c3]), 1);
        assert_eq!(book.contacts.len(), 3);
    }

    #[test]
    fn escapes_utf8_folding_qp_and_case_search_edges() {
        let text = "BEGIN:VCARD\r\nVERSION:4.0\r\nFN:R\\,ené\\; G\\nödel\r\n\
NOTE;ENCODING=QUOTED-PRINTABLE:caf=C3=A9 =26 =ZZ trailing=\r\n\
item1.email;type=work;pref=1:User@Example.COM\r\n\
TEL;TYPE=cell:+44 (20) 7946-0018\r\n\
X-CUSTOM:1234567890123456789012345678901234567890123456789012345678901234567890abc\r\n\
END:VCARD\r\n";
        let cards = parse(text).unwrap();
        assert_eq!(cards.len(), 1);
        assert_eq!(cards[0].name, "R,ené; G\nödel");
        assert_eq!(cards[0].note, "café & =ZZ trailing=");
        assert_eq!(cards[0].emails[0].kinds, vec!["work", "pref"]);
        assert!(cards[0].matches("example.com"));
        assert!(cards[0].matches("442079460018"));
        assert!(cards[0].matches("café"));
        assert!(!cards[0].matches("missing"));
        assert_eq!(unescape("a\\nb\\,c\\\\d\\é\\"), "a\nb,c\\dé");
        let out = export(&cards);
        assert!(out.lines().all(|l| l.len() <= 76));
        assert_eq!(parse(&out).unwrap(), cards);
    }
}
