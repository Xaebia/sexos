// SPDX-License-Identifier: GPL-3.0-only
//! What Gossip remembers, as text files in its folder:
//!
//! * `feeds.txt`: one subscription a line, `URL<TAB>TITLE`.
//! * `read.txt`: one read item a line, `FEED-HASH<TAB>ITEM-ID`, oldest first, at most
//!   [`READ_MAX`] lines (the oldest are forgotten first).
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

pub const READ_MAX: usize = 5000;

const SLOT_EMPTY: u32 = 0;
const SLOT_TOMB: u32 = u32::MAX;
const BASE_LIMIT: u32 = 1 << 30;
const HEX: &[u8; 16] = b"0123456789abcdef";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Subscription {
    pub url: String,
    pub title: String,
}

/// Exact FNV-1a 64-bit hex matching `crate::hash`, without allocating a `String`.
#[inline]
fn hash_hex_bytes(url: &str) -> [u8; 16] {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in url.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
    }
    let mut out = [0u8; 16];
    let mut i = 16usize;
    while i > 0 {
        i -= 1;
        out[i] = HEX[(h & 0xf) as usize];
        h >>= 4;
    }
    out
}

#[inline]
fn has_control(s: &str) -> bool {
    // Control chars are U+0000..=U+001F, U+007F, and U+0080..=U+009F (UTF-8 lead byte 0xC2).
    s.bytes().any(|b| b < 0x20 || b == 0x7f || b == 0xc2)
}

#[inline]
fn clean(s: &str) -> String {
    if !has_control(s) {
        return String::from(s);
    }
    s.chars().map(|c| if c.is_control() { ' ' } else { c }).collect()
}

#[inline]
fn clean_into<'a>(s: &'a str, scratch: &'a mut String) -> &'a str {
    if !has_control(s) {
        return s;
    }
    scratch.clear();
    scratch.reserve(s.len());
    for c in s.chars() {
        scratch.push(if c.is_control() { ' ' } else { c });
    }
    scratch.as_str()
}

#[inline]
fn fx_bytes(mut h: u64, bs: &[u8]) -> u64 {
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
fn hash_url(url: &str) -> u64 {
    fx_bytes(0, url.as_bytes())
}

#[inline]
fn hash_pair(feed_hex: &[u8], id: &[u8]) -> u64 {
    let h = fx_bytes(feed_hex.len() as u64, feed_hex);
    fx_bytes(h ^ 0x9e37_79b9_7f4a_7c15, id)
}

#[inline]
fn feed_index_contains(slots: &[u32], feeds: &[Subscription], url: &str, h: u64) -> bool {
    let mask = slots.len() - 1;
    let mut p = (h as usize) & mask;
    loop {
        let v = slots[p];
        if v == SLOT_EMPTY {
            return false;
        }
        if feeds[(v - 1) as usize].url == url {
            return true;
        }
        p = (p + 1) & mask;
    }
}

#[inline]
fn feed_index_insert(slots: &mut [u32], idx: usize, h: u64) {
    let mask = slots.len() - 1;
    let mut p = (h as usize) & mask;
    while slots[p] != SLOT_EMPTY {
        p = (p + 1) & mask;
    }
    slots[p] = (idx + 1) as u32;
}

fn build_feed_index(feeds: &[Subscription], extra: usize) -> Vec<u32> {
    let cap = ((feeds.len() + extra) * 2).max(16).next_power_of_two();
    let mut slots = vec![SLOT_EMPTY; cap];
    for (i, f) in feeds.iter().enumerate() {
        let h = hash_url(&f.url);
        if !feed_index_contains(&slots, feeds, &f.url, h) {
            feed_index_insert(&mut slots, i, h);
        }
    }
    slots
}

fn grow_feed_index(slots: &mut Vec<u32>, feeds: &[Subscription]) {
    let cap = (slots.len() * 2).max(16);
    *slots = vec![SLOT_EMPTY; cap];
    for (i, f) in feeds.iter().enumerate() {
        let h = hash_url(&f.url);
        if !feed_index_contains(slots, feeds, &f.url, h) {
            feed_index_insert(slots, i, h);
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Subscriptions {
    pub feeds: Vec<Subscription>,
}

impl Subscriptions {
    pub fn parse(text: &str) -> Subscriptions {
        let mut s = Subscriptions::default();
        let line_hint = text.len() / 48 + 1;
        let mut slots = vec![SLOT_EMPTY; (line_hint * 2).max(16).next_power_of_two()];
        let mut scratch = String::new();
        for line in text.lines() {
            let (raw_url, raw_title) = line.split_once('\t').unwrap_or((line, ""));
            let url = clean_into(raw_url.trim(), &mut scratch);
            if url.is_empty() {
                continue;
            }
            let h = hash_url(url);
            if feed_index_contains(&slots, &s.feeds, url, h) {
                continue;
            }
            if (s.feeds.len() + 1) * 10 > slots.len() * 7 {
                grow_feed_index(&mut slots, &s.feeds);
            }
            let idx = s.feeds.len();
            s.feeds.push(Subscription { url: String::from(url), title: clean(raw_title.trim()) });
            feed_index_insert(&mut slots, idx, h);
        }
        s
    }
    pub fn serialize(&self) -> String {
        let mut cap = 0usize;
        for f in &self.feeds {
            cap += f.url.len() + f.title.len() + 2;
        }
        let mut out = String::with_capacity(cap);
        for f in &self.feeds {
            out.push_str(&f.url);
            out.push('\t');
            out.push_str(&f.title);
            out.push('\n');
        }
        out
    }
    /// Adds a feed unless it is there already; true when added.
    pub fn add(&mut self, url: &str, title: &str) -> bool {
        let url = clean(url.trim());
        if url.is_empty() || self.feeds.iter().any(|f| f.url == url) {
            return false;
        }
        self.feeds.push(Subscription { url, title: clean(title.trim()) });
        true
    }
    /// Adds every new one; how many were new.
    pub fn merge(&mut self, subs: &[Subscription]) -> usize {
        if subs.len() <= 4 && self.feeds.len() <= 8 {
            return subs.iter().filter(|s| self.add(&s.url, &s.title)).count();
        }
        let mut slots = build_feed_index(&self.feeds, subs.len());
        let mut scratch = String::new();
        let mut added = 0usize;
        for sub in subs {
            let url = clean_into(sub.url.trim(), &mut scratch);
            if url.is_empty() {
                continue;
            }
            let h = hash_url(url);
            if feed_index_contains(&slots, &self.feeds, url, h) {
                continue;
            }
            if (self.feeds.len() + 1) * 10 > slots.len() * 7 {
                grow_feed_index(&mut slots, &self.feeds);
            }
            let idx = self.feeds.len();
            self.feeds.push(Subscription { url: String::from(url), title: clean(sub.title.trim()) });
            feed_index_insert(&mut slots, idx, h);
            added += 1;
        }
        added
    }
    pub fn remove(&mut self, url: &str) {
        self.feeds.retain(|f| f.url != url);
    }
    /// Sets the title of a feed, as its document gave it; true when it changed.
    pub fn retitle(&mut self, url: &str, title: &str) -> bool {
        let title = clean(title.trim());
        match self.feeds.iter_mut().find(|f| f.url == url) {
            Some(f) if !title.is_empty() && f.title != title => {
                f.title = title;
                true
            }
            _ => false,
        }
    }
}

#[derive(Clone, Default)]
pub struct ReadState {
    read: VecDeque<(String, String)>,
    /// Open-addressed index: `0` empty, `u32::MAX` tombstone, else `logical_idx + 1 + base`.
    slots: Vec<u32>,
    base: u32,
    tombstones: usize,
    has_dups: bool,
}

impl PartialEq for ReadState {
    fn eq(&self, other: &Self) -> bool {
        self.read == other.read
    }
}
impl Eq for ReadState {}

impl fmt::Debug for ReadState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReadState").field("read", &self.read).finish()
    }
}

impl ReadState {
    pub fn parse(text: &str) -> ReadState {
        let mut read = VecDeque::new();
        for l in text.lines() {
            if let Some((f, i)) = l.split_once('\t') {
                read.push_back((String::from(f), String::from(i)));
            }
        }
        let mut r = ReadState { read, slots: Vec::new(), base: 0, tombstones: 0, has_dups: false };
        r.rebuild_index();
        r
    }
    pub fn serialize(&self) -> String {
        let mut cap = 0usize;
        for (f, i) in &self.read {
            cap += f.len() + i.len() + 2;
        }
        let mut out = String::with_capacity(cap);
        for (f, i) in &self.read {
            out.push_str(f);
            out.push('\t');
            out.push_str(i);
            out.push('\n');
        }
        out
    }
    pub fn len(&self) -> usize {
        self.read.len()
    }
    pub fn is_empty(&self) -> bool {
        self.read.is_empty()
    }
    #[inline]
    fn find_slot(&self, f_bytes: &[u8], i_bytes: &[u8], h: u64) -> Option<usize> {
        if self.slots.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut p = (h as usize) & mask;
        loop {
            let v = self.slots[p];
            if v == SLOT_EMPTY {
                return None;
            }
            if v != SLOT_TOMB {
                let idx = (v - 1 - self.base) as usize;
                let (a, b) = &self.read[idx];
                if a.as_bytes() == f_bytes && b.as_bytes() == i_bytes {
                    return Some(p);
                }
            }
            p = (p + 1) & mask;
        }
    }
    #[inline]
    fn insert_slot(&mut self, idx: usize, h: u64) {
        let mask = self.slots.len() - 1;
        let mut p = (h as usize) & mask;
        let mut first_tomb = None;
        loop {
            let v = self.slots[p];
            if v == SLOT_EMPTY {
                let target = first_tomb.unwrap_or(p);
                if first_tomb.is_some() {
                    self.tombstones -= 1;
                }
                self.slots[target] = idx as u32 + 1 + self.base;
                return;
            }
            if v == SLOT_TOMB && first_tomb.is_none() {
                first_tomb = Some(p);
            }
            p = (p + 1) & mask;
        }
    }
    fn rebuild_index(&mut self) {
        self.base = 0;
        self.tombstones = 0;
        self.has_dups = false;
        if self.read.is_empty() {
            self.slots.clear();
            return;
        }
        let cap = (self.read.len() * 2).max(16).next_power_of_two();
        self.slots = vec![SLOT_EMPTY; cap];
        let mask = cap - 1;
        for (idx, (a, b)) in self.read.iter().enumerate() {
            let h = hash_pair(a.as_bytes(), b.as_bytes());
            let mut p = (h as usize) & mask;
            let mut dup = false;
            loop {
                let v = self.slots[p];
                if v == SLOT_EMPTY {
                    break;
                }
                let prev_idx = (v - 1) as usize;
                let (pa, pb) = &self.read[prev_idx];
                if pa == a && pb == b {
                    dup = true;
                    break;
                }
                p = (p + 1) & mask;
            }
            if dup {
                self.has_dups = true;
            } else {
                self.slots[p] = (idx + 1) as u32;
            }
        }
    }
    pub fn is_read(&self, feed: &str, id: &str) -> bool {
        let fh = hash_hex_bytes(feed);
        let mut scratch = String::new();
        let i = clean_into(id, &mut scratch);
        let h = hash_pair(&fh, i.as_bytes());
        self.find_slot(&fh, i.as_bytes(), h).is_some()
    }
    /// Marks an item read or unread; true when that changed anything.
    pub fn set(&mut self, feed: &str, id: &str, read: bool) -> bool {
        let fh = hash_hex_bytes(feed);
        let mut scratch = String::new();
        let i = clean_into(id, &mut scratch);
        let ib = i.as_bytes();
        let h = hash_pair(&fh, ib);
        let slot = self.find_slot(&fh, ib, h);
        match (slot, read) {
            (Some(_), true) | (None, false) => false,
            (None, true) => {
                if self.slots.is_empty()
                    || (self.read.len() + self.tombstones + 1) * 10 > self.slots.len() * 7
                    || self.tombstones * 4 > self.slots.len()
                    || self.base >= BASE_LIMIT
                {
                    let new_cap = ((self.read.len() + 1) * 2).max(16).next_power_of_two();
                    let prev_len = self.read.len();
                    let f_str = core::str::from_utf8(&fh).unwrap_or("");
                    self.read.push_back((String::from(f_str), String::from(i)));
                    if self.read.len() > READ_MAX {
                        let extra = self.read.len() - READ_MAX;
                        self.read.drain(..extra);
                        self.rebuild_index();
                    } else if self.slots.len() == new_cap && self.tombstones * 4 <= self.slots.len() && self.base < BASE_LIMIT {
                        self.insert_slot(prev_len, h);
                    } else {
                        self.rebuild_index();
                    }
                    return true;
                }
                let idx = self.read.len();
                let f_str = core::str::from_utf8(&fh).unwrap_or("");
                self.read.push_back((String::from(f_str), String::from(i)));
                self.insert_slot(idx, h);
                while self.read.len() > READ_MAX {
                    if self.has_dups {
                        self.read.pop_front();
                        self.rebuild_index();
                    } else if let Some((of, oi)) = self.read.pop_front() {
                        let oh = hash_pair(of.as_bytes(), oi.as_bytes());
                        let mask = self.slots.len() - 1;
                        let mut p = (oh as usize) & mask;
                        loop {
                            let v = self.slots[p];
                            if v == SLOT_EMPTY {
                                break;
                            }
                            if v == 1 + self.base {
                                self.slots[p] = SLOT_TOMB;
                                self.tombstones += 1;
                                break;
                            }
                            p = (p + 1) & mask;
                        }
                        self.base += 1;
                    }
                }
                true
            }
            (Some(p), false) => {
                let k = (self.slots[p] - 1 - self.base) as usize;
                self.read.remove(k);
                self.rebuild_index();
                true
            }
        }
    }
    /// Forgets everything read in a feed (when it is unsubscribed).
    pub fn forget(&mut self, feed: &str) {
        let fh = hash_hex_bytes(feed);
        self.read.retain(|(a, _)| a.as_bytes() != fh.as_slice());
        self.rebuild_index();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    #[test]
    fn hash_matches_crate_hash() {
        for u in ["", "http://a/1.xml", "https://feeds.example.org/café/rss.xml"] {
            assert_eq!(&hash_hex_bytes(u), crate::hash(u).as_bytes());
        }
    }

    #[test]
    fn read_state_eviction_dups_and_control_clean() {
        let mut r = ReadState::default();
        for k in 0..(READ_MAX + 250) {
            assert!(r.set("http://f", &format!("id-{k}"), true));
        }
        assert_eq!(r.len(), READ_MAX);
        assert!(!r.is_read("http://f", "id-0"));
        assert!(!r.is_read("http://f", "id-249"));
        assert!(r.is_read("http://f", "id-250"));
        assert!(r.is_read("http://f", &format!("id-{}", READ_MAX + 249)));
        // Control chars (ASCII and C1 U+0085) map to spaces consistently.
        assert!(r.set("http://f", "a\tb\u{0085}c", true));
        assert!(r.is_read("http://f", "a b c"));
        // Duplicate lines in parse keep earliest-remove semantics.
        let fh = crate::hash("http://f");
        let mut dup = ReadState::parse(&format!("{fh}\tx\n{fh}\ty\n{fh}\tx\n"));
        assert_eq!(dup.len(), 3);
        assert!(dup.set("http://f", "x", false));
        assert_eq!(dup.len(), 2);
        assert!(dup.is_read("http://f", "x"));
        assert!(dup.set("http://f", "x", false));
        assert!(!dup.is_read("http://f", "x"));
        assert_eq!(dup.serialize(), format!("{fh}\ty\n"));
        // Re-parsed ReadState matches equality and Debug.
        assert_eq!(ReadState::parse(&r.serialize()), r);
    }

    #[test]
    fn subscriptions_parse_and_merge_dedup_with_controls() {
        let s = Subscriptions::parse("http://a/1\tOne\nhttp://a/1\tDup\nhttp://a/2\u{0007}\tTwo\u{0085}!\n");
        assert_eq!(s.feeds.len(), 2);
        assert_eq!(s.feeds[1].url, "http://a/2 ");
        assert_eq!(s.feeds[1].title, "Two !");
        let mut t = Subscriptions::parse("http://a/1\tOne\n");
        let extra = alloc::vec![
            Subscription { url: String::from("http://a/1"), title: String::from("Dup") },
            Subscription { url: String::from("http://a/3"), title: String::from("Three") },
            Subscription { url: String::from("http://a/3"), title: String::from("Dup3") },
        ];
        assert_eq!(t.merge(&extra), 1);
        assert_eq!(t.feeds.len(), 2);
        assert_eq!(t.serialize(), "http://a/1\tOne\nhttp://a/3\tThree\n");
    }
}
