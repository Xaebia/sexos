// SPDX-License-Identifier: GPL-3.0-only
//! Sender & recipient contact autocomplete cache for Valentine (`#![no_std]` + `alloc`).

use alloc::collections::BinaryHeap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Reverse;

use crate::compose;
use crate::message;
use crate::store::Mailstore;

const MAX_CONTACTS: usize = 2048;
const INDEX_SLOTS: usize = 4096; // power of 2, load <= 0.50 for MAX_CONTACTS = 2048
const EMPTY_SLOT: (u32, u32) = (0, u32::MAX);
const FX_K: u64 = 0x517c_c1b7_2722_0a95;
const ONES: u64 = 0x0101_0101_0101_0101;
const HIGHS: u64 = 0x8080_8080_8080_8080;
const LOW7: u64 = 0x7f7f_7f7f_7f7f_7f7f;

const fn build_addr_lut(for_domain: bool) -> [bool; 128] {
    let mut lut = [false; 128];
    let mut b = 0x21u8;
    while b <= 0x7e {
        let bad = matches!(b, b'<' | b'>' | b',' | b';' | b'"' | b'\\' | b'(' | b')' | b':')
            || (for_domain && (b == b'[' || b == b']'));
        lut[b as usize] = !bad;
        b += 1;
    }
    lut
}

const LOCAL_OK: [bool; 128] = build_addr_lut(false);
const DOMAIN_OK: [bool; 128] = build_addr_lut(true);

#[inline(always)]
fn hash_bytes(mut bytes: &[u8]) -> u64 {
    let mut h = bytes.len() as u64;
    while bytes.len() >= 8 {
        let w = u64::from_ne_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        h = (h.rotate_left(5) ^ w).wrapping_mul(FX_K);
        bytes = &bytes[8..];
    }
    if bytes.len() >= 4 {
        let w = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as u64;
        h = (h.rotate_left(5) ^ w).wrapping_mul(FX_K);
        bytes = &bytes[4..];
    }
    for &b in bytes {
        h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(FX_K);
    }
    h ^ (h >> 33)
}

#[inline(always)]
fn slot_tag(hash: u64) -> u32 {
    (hash >> 32) as u32
}

/// Local open-addressed FxHash index over `items[..].email` (no tombstones; backward-shift delete).
/// Keeps `ContactCache`'s public struct layout and `PartialEq` semantics completely unchanged.
struct EmailIndex {
    slots: Vec<(u32, u32)>,
}

impl EmailIndex {
    fn from_items(items: &[Contact]) -> Self {
        let min_slots = items.len().saturating_mul(2).max(INDEX_SLOTS);
        let cap = min_slots.next_power_of_two();
        let mut idx = Self { slots: vec![EMPTY_SLOT; cap] };
        for (i, c) in items.iter().enumerate() {
            let b = c.email.as_bytes();
            let h = hash_bytes(b);
            idx.insert_hashed(items, i, b, h);
        }
        idx
    }

    #[inline]
    fn find_hashed(&self, items: &[Contact], email: &[u8], hash: u64) -> Option<usize> {
        let mask = self.slots.len() - 1;
        let tag = slot_tag(hash);
        let mut p = (hash as usize) & mask;
        loop {
            let (entry_tag, entry) = self.slots[p];
            if entry == u32::MAX {
                return None;
            }
            if entry_tag == tag {
                let i = entry as usize;
                if items[i].email.as_bytes() == email {
                    return Some(i);
                }
            }
            p = (p + 1) & mask;
        }
    }

    #[inline]
    fn insert_hashed(&mut self, items: &[Contact], item_idx: usize, email: &[u8], hash: u64) {
        let mask = self.slots.len() - 1;
        let tag = slot_tag(hash);
        let mut p = (hash as usize) & mask;
        loop {
            let (entry_tag, entry) = self.slots[p];
            if entry == u32::MAX
                || entry as usize == item_idx
                || (entry_tag == tag && items[entry as usize].email.as_bytes() == email)
            {
                self.slots[p] = (tag, item_idx as u32);
                return;
            }
            p = (p + 1) & mask;
        }
    }

    /// Removes the slot matching `email` via backward-shift deletion.
    #[inline]
    fn remove(&mut self, items: &[Contact], email: &[u8]) {
        let mask = self.slots.len() - 1;
        let h = hash_bytes(email);
        let tag = slot_tag(h);
        let mut p = (h as usize) & mask;
        loop {
            let (entry_tag, entry) = self.slots[p];
            if entry == u32::MAX {
                return;
            }
            if entry_tag == tag && items[entry as usize].email.as_bytes() == email {
                break;
            }
            p = (p + 1) & mask;
        }
        let mut hole = p;
        let mut scan = (hole + 1) & mask;
        loop {
            let slot = self.slots[scan];
            if slot.1 == u32::MAX {
                self.slots[hole] = EMPTY_SLOT;
                return;
            }
            let home = (hash_bytes(items[slot.1 as usize].email.as_bytes()) as usize) & mask;
            // Shift `scan` into `hole` iff `home` does not lie cyclically in (hole, scan].
            let in_range = if hole < scan {
                home > hole && home <= scan
            } else {
                home > hole || home <= scan
            };
            if !in_range {
                self.slots[hole] = slot;
                hole = scan;
            }
            scan = (scan + 1) & mask;
        }
    }

    /// Updates index after `items.swap_remove(removed_idx)` moved the former last element into `removed_idx`.
    #[inline]
    fn fixup_after_swap_remove(&mut self, items: &[Contact], removed_idx: usize) {
        if removed_idx < items.len() {
            let moved_email = items[removed_idx].email.as_bytes();
            let mask = self.slots.len() - 1;
            let h = hash_bytes(moved_email);
            let tag = slot_tag(h);
            let mut p = (h as usize) & mask;
            loop {
                let (entry_tag, entry) = self.slots[p];
                if entry == u32::MAX {
                    break;
                }
                if entry_tag == tag && entry as usize == items.len() {
                    self.slots[p] = (tag, removed_idx as u32);
                    break;
                }
                p = (p + 1) & mask;
            }
        }
    }
}

#[inline]
fn fold_ascii_borrow<'a>(s: &'a str, out: &'a mut String) -> &'a str {
    if !s.bytes().any(|b| b.is_ascii_uppercase()) {
        return s;
    }
    out.clear();
    out.reserve(s.len());
    out.push_str(s);
    out.make_ascii_lowercase();
    out.as_str()
}

#[inline(always)]
fn byte_eq_lower(hay_b: u8, lower_b: u8) -> bool {
    let case_bit = if lower_b.is_ascii_lowercase() { 0x20 } else { 0 };
    (hay_b | case_bit) == lower_b
}

#[inline(always)]
fn case_mask_for(lower_b: u8) -> u8 {
    if lower_b.is_ascii_lowercase() { 0x20 } else { 0 }
}

struct CiQuery<'a> {
    bytes: &'a [u8],
    first: u8,
    first_case: u8,
    last: u8,
    last_case: u8,
    last_off: usize,
    mid: &'a [u8],
}

impl<'a> CiQuery<'a> {
    #[inline]
    fn new(lower: &'a [u8]) -> Self {
        let last_off = lower.len() - 1;
        Self {
            bytes: lower,
            first: lower[0],
            first_case: case_mask_for(lower[0]),
            last: lower[last_off],
            last_case: case_mask_for(lower[last_off]),
            last_off,
            mid: if last_off > 1 { &lower[1..last_off] } else { &[] },
        }
    }

    #[inline(always)]
    fn matches_at(&self, hay: &[u8], pos: usize) -> bool {
        (hay[pos] | self.first_case) == self.first
            && (hay[pos + self.last_off] | self.last_case) == self.last
            && (self.mid.is_empty() || slice_eq_ascii_lower(&hay[pos + 1..pos + self.last_off], self.mid))
    }

    #[inline(always)]
    fn starts_with(&self, hay: &[u8]) -> bool {
        hay.len() >= self.bytes.len() && self.matches_at(hay, 0)
    }

    #[inline]
    fn contains(&self, hay: &[u8]) -> bool {
        let n = self.bytes.len();
        if n > hay.len() {
            return false;
        }
        let limit = hay.len() - n + 1;
        if n == 1 {
            return if hay.len() >= 16 {
                find_first_ci(hay, self.first, self.first_case).is_some()
            } else {
                hay.iter().any(|&b| (b | self.first_case) == self.first)
            };
        }
        if limit >= 16 {
            let mut off = 0;
            while off < limit {
                let Some(rel) = find_first_ci(&hay[off..limit], self.first, self.first_case) else {
                    return false;
                };
                let pos = off + rel;
                if (hay[pos + self.last_off] | self.last_case) == self.last
                    && (self.mid.is_empty() || slice_eq_ascii_lower(&hay[pos + 1..pos + self.last_off], self.mid))
                {
                    return true;
                }
                off = pos + 1;
            }
            return false;
        }
        let mut i = 0;
        while i < limit {
            if self.matches_at(hay, i) {
                return true;
            }
            i += 1;
        }
        false
    }
}

#[inline(always)]
fn slice_eq_ascii_lower(hay: &[u8], lower: &[u8]) -> bool {
    hay.len() == lower.len()
        && hay.iter().zip(lower).all(|(&x, &y)| byte_eq_lower(x, y))
}

#[inline]
fn starts_with_ascii_ci(hay: &[u8], lower: &[u8]) -> bool {
    hay.len() >= lower.len() && slice_eq_ascii_lower(&hay[..lower.len()], lower)
}

/// Borrow-free SWAR byte-equality mask: bit 7 of each matching lane is set, zero false positives.
#[inline(always)]
fn eq_mask_u64(word: u64, splat: u64) -> u64 {
    let x = word ^ splat;
    !(((x & LOW7).wrapping_add(LOW7)) | x | LOW7)
}

#[inline]
fn find_first_ci(hay: &[u8], lower_b: u8, case_bit: u8) -> Option<usize> {
    let case_mask = (case_bit as u64) * ONES;
    let splat = (lower_b as u64) * ONES;
    let mut i = 0;
    while i + 8 <= hay.len() {
        let w = u64::from_le_bytes([
            hay[i],
            hay[i + 1],
            hay[i + 2],
            hay[i + 3],
            hay[i + 4],
            hay[i + 5],
            hay[i + 6],
            hay[i + 7],
        ]);
        let m = eq_mask_u64(w | case_mask, splat);
        if m != 0 {
            return Some(i + (m.trailing_zeros() as usize >> 3));
        }
        i += 8;
    }
    while i < hay.len() {
        if (hay[i] | case_bit) == lower_b {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline(always)]
fn is_ascii_ws(b: u8) -> bool {
    b <= b' ' && matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

/// Single-pass ASCII name scorer: `3` prefix, `2` word-prefix, `1` substring, `0` miss.
/// Falls back to exact Unicode whitespace splitting only when a byte >= 0x80 is encountered.
#[inline]
fn score_name_ascii_ci(name: &str, q: &CiQuery<'_>) -> u8 {
    let nb = name.as_bytes();
    let n = q.bytes.len();
    if nb.len() < n {
        return 0;
    }
    if q.matches_at(nb, 0) {
        return 3;
    }
    let limit = nb.len() - n + 1;
    let mut found_sub = false;
    let mut prev_ws = is_ascii_ws(nb[0]);
    if nb[0] >= 0x80 {
        return score_name_unicode_ci(name, q);
    }
    let mut i = 1;
    while i < limit {
        let b = nb[i];
        if b >= 0x80 {
            return score_name_unicode_ci(name, q);
        }
        let ws = is_ascii_ws(b);
        if !ws && (b | q.first_case) == q.first && q.matches_at(nb, i) {
            if prev_ws {
                return 2;
            }
            found_sub = true;
        }
        prev_ws = ws;
        i += 1;
    }
    if found_sub { 1 } else { 0 }
}

#[cold]
fn score_name_unicode_ci(name: &str, q: &CiQuery<'_>) -> u8 {
    let nb = name.as_bytes();
    if starts_with_ascii_ci(nb, q.bytes) {
        return 3;
    }
    if name.split_whitespace().any(|w| q.starts_with(w.as_bytes())) {
        return 2;
    }
    if q.contains(nb) { 1 } else { 0 }
}

/// Fast ASCII-only single-pass bare-email check matching `compose::valid_address` bit-for-bit.
#[inline]
fn is_valid_bare_ascii_email(bytes: &[u8]) -> bool {
    let mut at = None;
    let mut has_dot = false;
    let mut prev_dot = false;
    for (i, &b) in bytes.iter().enumerate() {
        if b >= 128 {
            return false;
        }
        if b == b'@' {
            if at.is_some() || i == 0 {
                return false;
            }
            at = Some(i);
            prev_dot = true; // forbid leading '.' in domain
            continue;
        }
        if at.is_none() {
            if !LOCAL_OK[b as usize] {
                return false;
            }
        } else {
            if !DOMAIN_OK[b as usize] {
                return false;
            }
            if b == b'.' {
                if prev_dot {
                    return false;
                }
                has_dot = true;
                prev_dot = true;
            } else {
                prev_dot = false;
            }
        }
    }
    at.is_some_and(|pos| pos + 1 < bytes.len()) && has_dot && !prev_dot
}

/// Fast ASCII-only `compose::valid_address` + `message::address` + `extract_display_name_str`.
/// Returns `None` when the slice contains non-ASCII bytes, quotes, backslashes, or fails validation;
/// callers use `is_valid_ascii_or_fallback` to distinguish fast-reject from slow-path validation.
#[inline]
fn split_ascii_header_addr(trimmed: &str) -> Result<Option<(&str, &str)>, ()> {
    let bytes = trimmed.as_bytes();
    let mut lt = None;
    let mut gt = None;
    for (i, &b) in bytes.iter().enumerate() {
        if b >= 128 || b == b'"' || b == b'\\' {
            return Err(());
        }
        if (b < 0x20 && b != b'\t') || b == 0x7f {
            return Ok(None);
        }
        match b {
            b'<' => {
                if lt.is_some() || gt.is_some() {
                    return Ok(None);
                }
                lt = Some(i);
            }
            b'>' => {
                if lt.is_none() || gt.is_some() {
                    return Ok(None);
                }
                gt = Some(i);
            }
            _ => {}
        }
    }
    let (name, bare) = match (lt, gt) {
        (None, None) => ("", trimmed),
        (Some(s), Some(e)) if s < e && e + 1 == bytes.len() => {
            (trimmed[..s].trim(), trimmed[s + 1..e].trim())
        }
        _ => return Ok(None),
    };
    if is_valid_bare_ascii_email(bare.as_bytes()) {
        Ok(Some((name, bare)))
    } else {
        Ok(None)
    }
}

#[inline]
fn valid_bare_email(email: &str) -> bool {
    let bytes = email.as_bytes();
    if bytes.iter().all(|&b| b < 128) {
        is_valid_bare_ascii_email(bytes)
    } else {
        !bytes.iter().any(|&b| b == b'<' || b == b'>') && compose::valid_address(email)
    }
}

#[inline]
fn write_esc(s: &str, out: &mut String) {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut needs_esc = false;
    while i + 8 <= bytes.len() {
        let w = u64::from_ne_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        let hit = eq_mask_u64(w, (b'\\' as u64) * ONES)
            | eq_mask_u64(w, (b'\t' as u64) * ONES)
            | eq_mask_u64(w, (b'\n' as u64) * ONES)
            | eq_mask_u64(w, (b'\r' as u64) * ONES);
        if hit != 0 {
            needs_esc = true;
            break;
        }
        i += 8;
    }
    if !needs_esc {
        while i < bytes.len() {
            if matches!(bytes[i], b'\\' | b'\t' | b'\n' | b'\r') {
                needs_esc = true;
                break;
            }
            i += 1;
        }
    }
    if !needs_esc {
        out.push_str(s);
        return;
    }
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            _ => out.push(c),
        }
    }
}

#[inline]
fn push_u64(mut v: u64, out: &mut String) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    // SAFETY: `buf[pos..]` contains only ASCII digits `b'0'..=b'9'`.
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_i64(v: i64, out: &mut String) {
    if v < 0 {
        out.push('-');
        push_u64(v.unsigned_abs(), out);
    } else {
        push_u64(v as u64, out);
    }
}

#[inline]
fn unesc_borrow<'a>(s: &'a str, scratch: &'a mut String) -> &'a str {
    if !s.as_bytes().contains(&b'\\') {
        return s;
    }
    scratch.clear();
    scratch.reserve(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('t') => scratch.push('\t'),
                Some('n') => scratch.push('\n'),
                Some('\\') => scratch.push('\\'),
                Some(x) => scratch.push(x),
                None => break,
            }
        } else {
            scratch.push(c);
        }
    }
    scratch.as_str()
}

#[inline]
fn has_control_char(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i + 8 <= bytes.len() {
        let w = u64::from_ne_bytes([
            bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3],
            bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7],
        ]);
        // Non-ASCII bytes (>= 0x80) go to exact UTF-8 check for U+0080..U+009F.
        if (w & HIGHS) != 0 {
            return s.chars().any(char::is_control);
        }
        // Any byte < 0x20 or == 0x7f: borrow-free exact check.
        let lt_20 = !(((w & LOW7).wrapping_add(0x6060_6060_6060_6060)) | w | LOW7);
        let eq_7f = eq_mask_u64(w, 0x7f7f_7f7f_7f7f_7f7f);
        if (lt_20 | eq_7f) != 0 {
            return true;
        }
        i += 8;
    }
    while i < bytes.len() {
        let b = bytes[i];
        if b >= 0x80 {
            return s.chars().any(char::is_control);
        }
        if b < 0x20 || b == 0x7f {
            return true;
        }
        i += 1;
    }
    false
}

#[inline]
fn for_each_address(s: &str, mut f: impl FnMut(&str)) {
    let bytes = s.as_bytes();
    let mut in_quotes = false;
    let mut start = 0;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'"' => in_quotes = !in_quotes,
            b',' if !in_quotes => {
                f(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    f(&s[start..]);
}

#[inline]
fn extract_display_name_str(raw: &str) -> &str {
    if let Some((before, _)) = raw.split_once('<') {
        return before.trim().trim_matches('"').trim();
    }
    ""
}

#[inline]
fn clean_display_name_str<'a>(name: &'a str, email: &str) -> &'a str {
    let trimmed = name.trim().trim_matches('"').trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case(email) {
        return "";
    }
    let bad = if trimmed.is_ascii() {
        trimmed.bytes().any(|b| b < 0x20 || b == 0x7f || b == b'<' || b == b'>')
    } else {
        trimmed.chars().any(|c| c.is_control() || c == '<' || c == '>')
    };
    if bad { "" } else { trimmed }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Contact {
    pub name: String,
    pub email: String,
    pub count: u32,
    pub last_seen: i64,
}

impl Contact {
    pub fn formatted(&self) -> String {
        let email = self.email.trim();
        let clean = clean_display_name_str(&self.name, email);
        if clean.is_empty() {
            email.to_string()
        } else if clean.contains([',', ';', ':', '<', '>', '@', '"', '(', ')', '\\', '.']) {
            format!("\"{}\" <{}>", clean.replace('\\', "\\\\").replace('"', "\\\""), email)
        } else {
            format!("{clean} <{email}>")
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ContactCache {
    pub items: Vec<Contact>,
}

impl ContactCache {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn observe_indexed(
        &mut self,
        idx: &mut EmailIndex,
        email_buf: &mut String,
        name: &str,
        email: &str,
        timestamp: i64,
        prevalidated: bool,
    ) {
        let email_norm = fold_ascii_borrow(email.trim(), email_buf);
        if !prevalidated && !valid_bare_email(email_norm) {
            return;
        }
        let email_bytes = email_norm.as_bytes();
        let hash = hash_bytes(email_bytes);
        if let Some(pos) = idx.find_hashed(&self.items, email_bytes, hash) {
            let existing = &mut self.items[pos];
            existing.count = existing.count.saturating_add(1);
            if timestamp > existing.last_seen {
                existing.last_seen = timestamp;
            }
            if existing.name.is_empty() {
                let clean_name = clean_display_name_str(name, email_norm);
                if !clean_name.is_empty() {
                    existing.name = clean_name.to_string();
                }
            }
            return;
        }
        let clean_name = clean_display_name_str(name, email_norm);
        if self.items.len() >= MAX_CONTACTS {
            if let Some((worst_idx, _)) = self
                .items
                .iter()
                .enumerate()
                .min_by_key(|(_, c)| (c.count, c.last_seen))
            {
                idx.remove(&self.items, self.items[worst_idx].email.as_bytes());
                self.items.swap_remove(worst_idx);
                idx.fixup_after_swap_remove(&self.items, worst_idx);
            }
        }
        let new_idx = self.items.len();
        let email_owned = email_norm.to_string();
        self.items.push(Contact {
            name: clean_name.to_string(),
            email: email_owned,
            count: 1,
            last_seen: timestamp,
        });
        idx.insert_hashed(&self.items, new_idx, self.items[new_idx].email.as_bytes(), hash);
    }

    pub fn observe(&mut self, name: &str, email: &str, timestamp: i64) {
        let email_norm = email.trim().to_ascii_lowercase();
        if email_norm.contains(['<', '>']) || !compose::valid_address(&email_norm) {
            return;
        }
        let clean_name = clean_display_name_str(name, &email_norm);
        if let Some(existing) = self.items.iter_mut().find(|c| c.email == email_norm) {
            existing.count = existing.count.saturating_add(1);
            if timestamp > existing.last_seen {
                existing.last_seen = timestamp;
            }
            if existing.name.is_empty() && !clean_name.is_empty() {
                existing.name = clean_name.to_string();
            }
            return;
        }
        if self.items.len() >= MAX_CONTACTS {
            if let Some((worst_idx, _)) = self
                .items
                .iter()
                .enumerate()
                .min_by_key(|(_, c)| (c.count, c.last_seen))
            {
                self.items.swap_remove(worst_idx);
            }
        }
        self.items.push(Contact {
            name: clean_name.to_string(),
            email: email_norm,
            count: 1,
            last_seen: timestamp,
        });
    }

    #[inline]
    fn observe_header_indexed(
        &mut self,
        idx: &mut EmailIndex,
        email_buf: &mut String,
        header: &str,
        timestamp: i64,
    ) {
        if has_control_char(header) {
            return;
        }
        for_each_address(header, |part| {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                return;
            }
            let (name, addr) = match split_ascii_header_addr(trimmed) {
                Ok(Some(pair)) => pair,
                Ok(None) => return,
                Err(()) => {
                    if !compose::valid_address(trimmed) {
                        return;
                    }
                    (extract_display_name_str(trimmed), message::address(trimmed))
                }
            };
            self.observe_indexed(idx, email_buf, name, addr, timestamp, true);
        });
    }

    /// Parses comma-separated RFC 5322 addresses (`Alice <a@x.org>, b@x.org`).
    pub fn observe_header(&mut self, header: &str, timestamp: i64) {
        if has_control_char(header) {
            return;
        }
        for_each_address(header, |part| {
            let trimmed = part.trim();
            if trimmed.is_empty() || !compose::valid_address(trimmed) {
                return;
            }
            let addr = message::address(trimmed);
            let name = extract_display_name_str(trimmed);
            self.observe(name, addr, timestamp);
        });
    }

    /// Rebuilds/augments the cache from all messages in the offline `Mailstore` in O(1) per address.
    pub fn ingest_store(&mut self, store: &Mailstore) {
        let mut idx = EmailIndex::from_items(&self.items);
        let mut email_buf = String::with_capacity(64);
        for a in &store.accounts {
            self.observe_indexed(&mut idx, &mut email_buf, &a.name, &a.email, 0, false);
        }
        for f in &store.folders {
            for m in &f.mail {
                self.observe_header_indexed(&mut idx, &mut email_buf, &m.from, m.date);
                self.observe_header_indexed(&mut idx, &mut email_buf, &m.to, m.date);
            }
        }
    }

    /// Returns up to `limit` matching contacts for the query substring without per-contact allocs.
    pub fn suggest(&self, query: &str, limit: usize) -> Vec<&Contact> {
        let q = query.trim();
        if q.is_empty() || limit == 0 {
            return Vec::new();
        }
        let mut q_buf = String::new();
        let qb = fold_ascii_borrow(q, &mut q_buf).as_bytes();
        let cq = CiQuery::new(qb);
        // Max-heap with worst winner at root: lowest tier, lowest count, oldest last_seen, highest email.
        let mut top: BinaryHeap<(Reverse<u8>, Reverse<u32>, Reverse<i64>, &str, usize)> =
            BinaryHeap::new();
        for (i, c) in self.items.iter().enumerate() {
            let eb = c.email.as_bytes();
            let tier = if cq.starts_with(eb) {
                3u8
            } else {
                let ns = score_name_ascii_ci(&c.name, &cq);
                if ns >= 2 {
                    ns
                } else if ns == 1 || cq.contains(eb) {
                    1u8
                } else {
                    continue;
                }
            };
            let entry = (Reverse(tier), Reverse(c.count), Reverse(c.last_seen), c.email.as_str(), i);
            if top.len() < limit {
                top.push(entry);
            } else if let Some(mut root) = top.peek_mut() {
                if (tier, c.count, c.last_seen, Reverse(c.email.as_str()))
                    > (root.0 .0, root.1 .0, root.2 .0, Reverse(root.3))
                {
                    *root = entry;
                }
            }
        }
        let mut winners = top.into_vec();
        winners.sort_unstable_by(|a, b| {
            b.0 .0
                .cmp(&a.0 .0)
                .then_with(|| b.1 .0.cmp(&a.1 .0))
                .then_with(|| b.2 .0.cmp(&a.2 .0))
                .then_with(|| a.3.cmp(b.3))
        });
        winners.into_iter().map(|w| &self.items[w.4]).collect()
    }

    pub fn to_text(&self) -> String {
        let mut out = String::with_capacity(self.items.len() * 48);
        for c in &self.items {
            write_esc(&c.email, &mut out);
            out.push('\t');
            write_esc(&c.name, &mut out);
            out.push('\t');
            push_u64(c.count as u64, &mut out);
            out.push('\t');
            push_i64(c.last_seen, &mut out);
            out.push('\n');
        }
        out
    }

    pub fn parse(text: &str) -> Self {
        let mut cache = Self::new();
        let mut idx = EmailIndex::from_items(&cache.items);
        let mut email_scratch = String::new();
        let mut name_scratch = String::new();
        let mut email_buf = String::new();
        for line in text.lines() {
            let mut f = line.split('\t');
            let Some(raw_email) = f.next() else { continue };
            let email = unesc_borrow(raw_email, &mut email_scratch);
            let name = f.next().map(|s| unesc_borrow(s, &mut name_scratch)).unwrap_or("");
            let count = f.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(1).max(1);
            let last_seen = f.next().and_then(|s| s.parse::<i64>().ok()).unwrap_or(0);
            let email_norm = fold_ascii_borrow(email.trim(), &mut email_buf);
            let email_bytes = email_norm.as_bytes();
            let hash = hash_bytes(email_bytes);
            if let Some(pos) = idx.find_hashed(&cache.items, email_bytes, hash) {
                let existing = &mut cache.items[pos];
                existing.count = existing.count.saturating_add(count);
                if last_seen > existing.last_seen {
                    existing.last_seen = last_seen;
                }
                if existing.name.is_empty() {
                    let clean_name = clean_display_name_str(name, email_norm);
                    if !clean_name.is_empty() {
                        existing.name = clean_name.to_string();
                    }
                }
                continue;
            }
            if !valid_bare_email(email_norm) {
                continue;
            }
            let clean_name = clean_display_name_str(name, email_norm);
            if cache.items.len() >= MAX_CONTACTS {
                if let Some((worst_idx, _)) = cache
                    .items
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, c)| (c.count, c.last_seen))
                {
                    let worst = &cache.items[worst_idx];
                    if (count, last_seen) <= (worst.count, worst.last_seen) {
                        continue;
                    }
                    idx.remove(&cache.items, worst.email.as_bytes());
                    cache.items.swap_remove(worst_idx);
                    idx.fixup_after_swap_remove(&cache.items, worst_idx);
                }
            }
            let new_idx = cache.items.len();
            let email_owned = email_norm.to_string();
            cache.items.push(Contact {
                name: clean_name.to_string(),
                email: email_owned,
                count,
                last_seen,
            });
            idx.insert_hashed(&cache.items, new_idx, cache.items[new_idx].email.as_bytes(), hash);
        }
        cache
    }
}

/// Extracts the active recipient fragment after the last unquoted comma.
pub fn active_token(field_text: &str) -> &str {
    let mut in_quotes = false;
    let mut last_comma = None;
    for (i, b) in field_text.bytes().enumerate() {
        match b {
            b'"' => in_quotes = !in_quotes,
            b',' if !in_quotes => last_comma = Some(i),
            _ => {}
        }
    }
    match last_comma {
        Some(i) => field_text[i + 1..].trim_start(),
        None => field_text.trim_start(),
    }
}

/// Replaces the active trailing recipient fragment with `contact.formatted()` followed by `", "`.
pub fn apply_suggestion(field_text: &str, contact: &Contact) -> String {
    let mut in_quotes = false;
    let mut last_comma = None;
    for (i, b) in field_text.bytes().enumerate() {
        match b {
            b'"' => in_quotes = !in_quotes,
            b',' if !in_quotes => last_comma = Some(i),
            _ => {}
        }
    }
    let formatted = contact.formatted();
    match last_comma {
        Some(i) => {
            let prefix = field_text[..=i].trim_end();
            format!("{prefix} {formatted}, ")
        }
        None => format!("{formatted}, "),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::fmt::Write;

    #[test]
    fn suggest_ranks_prefix_and_frequency() {
        let mut cache = ContactCache::new();
        cache.observe_header("Alice Lovelace <alice@example.org>, Bob <bob@example.org>", 100);
        cache.observe_header("Alice Lovelace <alice@example.org>", 200);
        cache.observe_header("Mallory <mal@ali.org>", 300);

        let hits = cache.suggest("ali", 5);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].email, "alice@example.org");
        assert_eq!(hits[0].count, 2);
        assert_eq!(hits[1].email, "mal@ali.org");
    }

    #[test]
    fn token_completion_and_persistence_round_trip() {
        let mut cache = ContactCache::new();
        cache.observe("Ada Lovelace", "ada@analytical.org", 12345);
        let tok = active_token("bob@x.org, ad");
        assert_eq!(tok, "ad");
        let hits = cache.suggest(tok, 4);
        assert_eq!(apply_suggestion("bob@x.org, ad", hits[0]), "bob@x.org, Ada Lovelace <ada@analytical.org>, ");

        let saved = cache.to_text();
        let loaded = ContactCache::parse(&saved);
        assert_eq!(loaded, cache);
    }

    #[test]
    fn indexed_parse_eviction_and_backward_shift_integrity() {
        let mut text = String::new();
        for i in 0..(MAX_CONTACTS + 200) {
            let _ = write!(text, "u{i}@example.org\tUser {i}\t{}\t{}\n", 1 + (i % 5), i);
        }
        // Re-observe earlier high-count addresses to verify hash lookups survive evictions.
        text.push_str("u4@example.org\t\t10\t99999\n");
        let loaded = ContactCache::parse(&text);
        assert_eq!(loaded.items.len(), MAX_CONTACTS);
        let u4 = loaded.items.iter().find(|c| c.email == "u4@example.org").unwrap();
        assert_eq!(u4.count, 15);
        assert_eq!(u4.last_seen, 99999);
        assert_eq!(u4.name, "User 4");
        // Verify escape round-trip, negative timestamp, 1-char suggest, and UTF-8 preservation.
        let mut esc_cache = ContactCache::new();
        esc_cache.observe("A\\B\tC\nD", "ab@example.org", -77);
        esc_cache.observe("Renée Café", "renée@example.org", 88);
        let saved = esc_cache.to_text();
        assert_eq!(ContactCache::parse(&saved), esc_cache);
        let one = esc_cache.suggest("b", 5);
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].email, "ab@example.org");
        let utf8 = esc_cache.suggest("café", 5);
        assert_eq!(utf8.len(), 1);
        assert_eq!(utf8[0].email, "renée@example.org");
    }
}
